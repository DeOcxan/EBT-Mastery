"""The energy check before M1 (design.md section 4.9, item 23; docs/method.md section 26.11): the
GPU's energy from NVML's cumulative energy counter over idle, load and idle (`tools.energy`), on
CUDA, the platform v1.1 is timed on (owner, 2026-12-31).

usage: python -m tools.v11_budget energy-check OUTPUT_DIR [--max-hours H] [--settle-load 1.5]
       [--settle-minutes 15] [--idle-seconds 300] [--load-seconds 600] [--interval-seconds 30]
       [--device {cpu,cuda}] [--dry-run]

After the wait for an idle GPU (`common.settle_for`, recorded in the invocation in command.json as
`measure` records it), it records 5 minutes idle, 10 minutes of load and 5 minutes idle. The load is
the heat soak's workload, run by its own code (`heat_soak.soak`, one window of the load's length):
M1's training step at the largest setting of the grid that fits in memory, in its own process; its
logs go to a temporary directory and their lines into the record, never into M1's logs. Per
interval of 30 s: the GPU's energy (`tools.energy.GpuEnergy`, the counter's difference, never
instantaneous power; null with the reason where the driver does not expose the counter) and the
thermal state at its end (`tools.v11_budget.machine.thermal`).

The checks, this project's conventions (owner, 2026-12-02 and 2026-12-03), each reported as passed
or failed:

- `load_above_idle`: under load, the GPU's mean power above its idle power (the mean of the two
  idle phases); a phase with any interval whose energy was not read has no mean power, so the
  check fails: incomplete energy data stops the check, never averaged over (`phase_gpu`);
- `counter_consistent`: over the load phase the counter's difference between the phase's two ends
  against `nvmlDeviceGetPowerUsage` polled every 0.1 s and integrated over the same span, within
  NVML's ±5% (`tools.energy.CounterCheck`, `tools.energy.POWER_ACCURACY`); the check does not read
  the counter between the two ends, since frequent reads make it lose energy (method.md section
  26.11).

Both checks are of internal consistency: that the counter moves with the load and agrees with the
polled power, not that either is accurate, since a rented pod has no external meter (method.md
section 26.11).

It refuses to start when Zeus would read through its daemon (`tools.energy.require_no_zeusd`). The
record's `verdict` is "failed" when any check failed. It writes energy_check.json once, with the
device type, prints the verdict and then raises `VerdictFailed` when the verdict is "failed": the
record is kept and the command exits 4 (`tools/v11_budget/__main__.py`), so that a failed check
never reads as a complete run. A directory that holds the record is left as it is: the subcommand
reports it with its verdict and exits as the run that wrote it did. --device cpu runs the same path
for the tests, every GPU figure null. --dry-run: 30 s per phase, refused under results/. No other
tool imports this module.
"""

import argparse
import statistics
import tempfile
import threading
import time
from functools import partial
from pathlib import Path

from equipoise.experiments.cli import V1_1_DEVICES
from equipoise.results import read_json, write_json
from tools.energy import CounterCheck, GpuEnergy, NoGpuEnergy, power_reader, require_no_zeusd
from tools.measurement import exit_on_signals
from tools.v11_budget import heat_soak, machine, measure
from tools.v11_budget.common import (
    add_dry_run_argument,
    add_settle_arguments,
    record_settle,
    settle_for,
)

RECORD = "energy_check.json"
IDLE_SECONDS, LOAD_SECONDS, INTERVAL_SECONDS, DRY_SECONDS = 300.0, 600.0, 30.0, 30.0
PHASES = ("idle_before", "load", "idle_after")


def phase_gpu(intervals: list[dict]) -> dict:
    """The GPU's mean power over a phase's intervals (mW): their energy (mJ) over their seconds,
    when every interval's energy was read; null otherwise, so that `load_above_idle` fails. An
    interval whose energy was not read is never left out of the mean: incomplete energy data
    stops the check rather than being averaged over, since a mean over the intervals that happen
    to be read is a mean over another span than the phase's (owner, 2027-01-01; until 2026-12-31
    unread intervals were skipped). mJ per second is mW, with no factor."""
    seconds = sum(i["seconds"] for i in intervals)
    if not intervals or seconds <= 0 or any(i["gpu"]["gpu_mj"] is None for i in intervals):
        return {"gpu_mw": None}
    return {"gpu_mw": sum(i["gpu"]["gpu_mj"] for i in intervals) / seconds}


def checks(phases: dict, counter: dict | None) -> dict:
    """The two checks: the GPU's mean power under load above its idle power (the mean of the two
    idle phases), and the energy counter's difference over the load phase within the tolerance of
    the power integrated over the same span (`counter_consistent`; failed, with the reason, when it
    was not checked). A check whose numbers are missing fails, with the reason."""
    gpu = {p: phases[p]["gpu_mw"] for p in PHASES}
    found = {}
    if None in gpu.values():
        found["load_above_idle"] = {"passed": False, "reason": "a phase lacks GPU power"}
    else:
        idle = statistics.fmean((gpu["idle_before"], gpu["idle_after"]))
        found["load_above_idle"] = {"passed": gpu["load"] > idle, "gpu_load_mw": gpu["load"],
                                    "gpu_idle_mw": idle, "reason": None}  # fmt: skip
    if counter is None:
        found["counter_consistent"] = {"passed": False, "reason": "the counter was not checked"}
    else:
        found["counter_consistent"] = {
            "passed": counter["counter_consistent"], "ratio": counter["ratio"],
            "tolerance": counter["tolerance"], "reason": counter["reason"],
        }  # fmt: skip
    return found


def gpu_reader(device: str):
    """The GPU's energy windows of `device`: NVML's counter on CUDA (`GpuEnergy`), null with the
    reason elsewhere (`NoGpuEnergy`)."""
    if machine.device_type(device) == "cuda":
        return GpuEnergy(machine.device_index(device))
    return NoGpuEnergy(device)


class VerdictFailed(Exception):
    """A complete energy check whose record's verdict is "failed": its record is written and
    kept, and the command exits `__main__.VERDICT_FAILED`."""


def verdict(found: dict) -> str:
    """ "passed" when every check passed, "failed" otherwise."""
    return "passed" if all(c["passed"] for c in found.values()) else "failed"


class Recorder:
    """The intervals of one energy check: the GPU's energy windows and thermal readings."""

    def __init__(self, interval: float, gpu, thermal, clock=time.monotonic,
                 sleep=time.sleep) -> None:  # fmt: skip
        self.interval, self.gpu, self.thermal = interval, gpu, thermal
        self.clock, self.sleep = clock, sleep
        self.intervals = []
        self.begun = self.start = clock()
        self.window = self.gpu.begin()

    def phase(self, name: str, running) -> None:
        """Record intervals of the phase `name` while `running()` is true, each measured from its
        own start (`start`, the end of the one before), so that the time `close` takes counts in
        the next interval and does not lengthen it."""
        while running():
            self.sleep(max(0.0, self.interval - (self.clock() - self.start)))
            self.close(name)

    def close(self, name: str) -> None:
        gpu = self.gpu.end(self.window)
        now, self.window = self.clock(), self.gpu.begin()
        self.intervals.append({
            "index": len(self.intervals), "phase": name, "start_seconds": self.start - self.begun,
            "seconds": now - self.start, "gpu": gpu, machine.THERMAL_KEY: self.thermal(),
        })  # fmt: skip
        self.start = now

    def summary(self) -> dict:
        return {p: phase_gpu([i for i in self.intervals if i["phase"] == p]) for p in PHASES}


def until(end: float, clock=time.monotonic):
    """Whether `clock` is still before `end`. A phase of a given length ends that long after the
    start of its first interval (`Recorder.start`): counted from a later moment, its last interval
    would end just before the phase does, and one more would be recorded."""
    return lambda: clock() < end


def run(args: argparse.Namespace) -> bool:
    out = args.output
    if (out / RECORD).exists():
        print(f"energy-check: {out / RECORD} exists; nothing to do")
        report_verdict(out, read_json(out / RECORD)["verdict"])
        return True
    idle_seconds, load_seconds = (DRY_SECONDS, DRY_SECONDS) if args.dry_run else (
        args.idle_seconds, args.load_seconds)  # fmt: skip
    needed = (2 * idle_seconds + load_seconds) / 3600 + args.settle_minutes / 60
    if args.max_hours is not None and args.max_hours < needed:
        print(f"energy-check: needs {needed:.2f} h, given {args.max_hours}; not started")
        return False
    kind = machine.device_type(args.device)
    if kind == "cuda":
        require_no_zeusd()
    exit_on_signals()
    record_settle(out, args.command, settle_for(args.device, args.settle_load,
                                               args.settle_minutes))  # fmt: skip
    grid_args = measure_arguments(args)
    env = machine.child_environment(args.device)
    recorder = Recorder(min(args.interval_seconds, idle_seconds),
                        gpu_reader(args.device),
                        lambda: machine.thermal(args.device))  # fmt: skip
    recorder.phase("idle_before", until(recorder.start + idle_seconds))
    workload, logs = {}, tempfile.TemporaryDirectory()
    grid_args.output = Path(logs.name)
    grid_args.soak_window_seconds = load_seconds

    def load() -> None:
        workload.update(heat_soak.soak(grid_args, env, measure.grid(grid_args)))

    thread = threading.Thread(target=load, daemon=True)  # a signal ends this process: the child too
    polling = None if kind != "cuda" else CounterCheck(
        recorder.gpu, partial(power_reader, machine.device_index(args.device)))  # fmt: skip
    pollers = [] if polling is None else [threading.Thread(target=polling.run, daemon=True)]
    thread.start()
    for poller in pollers:
        poller.start()
    recorder.phase("load", thread.is_alive)
    thread.join()
    if polling is not None:
        polling.stop()
    for poller in pollers:
        poller.join()
    counter = None if polling is None else polling.result()
    log_lines = (Path(logs.name) / "timing.log").read_text().splitlines()
    logs.cleanup()
    recorder.phase("idle_after", until(recorder.start + idle_seconds))
    phases = recorder.summary()
    found = checks(phases, counter)
    write_json(out / RECORD, {
        "device": kind,
        "phases_seconds": {"idle_before": idle_seconds, "load": load_seconds,
                           "idle_after": idle_seconds},
        "interval_seconds": recorder.interval, "dry": args.dry_run,
        "gpu_reason": recorder.gpu.reason, "workload": workload, "workload_log": log_lines,
        "intervals": recorder.intervals, "phases": phases, "checks": found,
        "counter_check": counter, "verdict": verdict(found),
    })  # fmt: skip
    for name, check in found.items():
        shown = "passed" if check["passed"] else "FAILED"
        print(f"energy-check {name}: {shown}"
              + (f" ({check['reason']})" if check.get("reason") else ""))  # fmt: skip
    report_verdict(out, verdict(found))
    return True


def report_verdict(out: Path, found: str) -> None:
    """Print the verdict line; VerdictFailed when it is "failed" (the record stays)."""
    print(f"energy-check verdict: {found}")
    if found != "passed":
        raise VerdictFailed(f"the verdict in {out / RECORD} is {found}; the record is kept")


def measure_arguments(args: argparse.Namespace) -> argparse.Namespace:
    """M1's grid and settings at their defaults (the dry run's grid for a dry run), with the
    heat soak's options for one window of the load's length."""
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    measure.add_arguments(parser)
    grid_args = parser.parse_args([str(args.output), "--device", args.device])
    grid_args.dry_run = args.dry_run
    if args.dry_run:
        measure.dry_grid(grid_args)
    grid_args.soak_minimum_windows = grid_args.soak_maximum_windows = 1
    return grid_args


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--idle-seconds", type=float, default=IDLE_SECONDS)
    parser.add_argument("--load-seconds", type=float, default=LOAD_SECONDS)
    parser.add_argument("--interval-seconds", type=float, default=INTERVAL_SECONDS)
    parser.add_argument("--device", default="cuda", choices=list(V1_1_DEVICES))
    add_settle_arguments(parser)
    add_dry_run_argument(parser)
