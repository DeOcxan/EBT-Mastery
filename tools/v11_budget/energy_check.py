"""The energy check before M1 (design.md section 4.9, item 23, option 3; owner, 2026-12-02;
docs/method.md section 26.11): chip energy from zeus-apple-silicon against the system's input
energy from the power telemetry, over idle, load and idle (`tools.energy`).

usage: python -m tools.v11_budget energy-check OUTPUT_DIR [--settle-load 1.5]
       [--settle-minutes 15] [--idle-seconds 300] [--load-seconds 600] [--interval-seconds 30]
       [--device {cpu,mps,cuda}] [--dry-run]

After the wait for a settled machine (`common.settle`, recorded in the invocation in command.json
as `measure` records it), it records 5 minutes idle, 10 minutes of load and 5 minutes idle. The
load is the heat soak's workload, run by its own code (`heat_soak.soak`, one window of the load's
length): M1's training step at the largest setting of the grid that fits in memory, in its own
process; its logs go to a temporary directory and their lines into the record, never into M1's
logs. Per interval of 30 s: the chip energy by component (CPU, GPU, ANE, DRAM), the system energy
of the interval (`tools.energy.system_energy`), the thermal pressure level at its end
(`tools.measurement.thermal_pressure`) and the battery state at both ends.

The telemetry is published about once a minute, 60 one-second samples at a time, so an interval of
30 s often holds no new sample (its system figure is then null, with the reason). The checks
therefore use each phase's mean system power over the samples published inside the phase
(`phase_system`), and the chip's mean power over the phase's intervals. The checks, this
project's conventions (owner, 2026-12-02), each reported as passed or failed, none stopping the
unit:

- `idle_agreement`: the two idle phases' mean system power within 5% of each other;
- `load_above_idle`: under load, the GPU's mean power and the system's mean power above idle (the
  mean of the two idle phases);
- `system_covers_chip`: the system's power above idle at least the chip's power above idle, within
  the measurement's resolution, taken as the difference between the two idle phases' system power;
- `no_battery_window`: no interval during which the battery charged or discharged.

On CUDA (--device cuda; method.md section 26.11) the main source is the GPU's energy from NVML's
cumulative energy counter through Zeus (`tools.energy.GpuEnergy`), recorded in the chip's fields
with the GPU's alone filled, null with the reason where the driver does not expose the counter
(never instantaneous power); the thermal state is NVML's (`tools.v11_budget.machine`); there is
no system reading, so `idle_agreement`, `system_covers_chip` and `no_battery_window` report
"not applicable on this platform" (passed null) and `load_above_idle` compares the GPU's power
alone. The counter itself is checked over the load phase (`tools.energy.CounterCheck`): its
difference against `nvmlDeviceGetPowerUsage` polled every 0.1 s and integrated over the same
span, within NVML's ±5% (`counter_consistent`, `tools.energy.POWER_ACCURACY`), and its update
period, the median interval between its changes when polled every 5 ms for 5 s. It refuses to
start when Zeus would read through its daemon (`tools.energy.require_no_zeusd`). The record's
`verdict` is "failed" when any check that applies failed.

It writes energy_check.json once, with the device type, prints the verdict and then raises
`VerdictFailed` when the verdict is "failed": the record is kept and the command exits 4
(`tools/v11_budget/__main__.py`), so that a failed check never reads as a complete run. A
directory that holds the record is left as it is: the subcommand reports it with its verdict
and exits as the run that wrote it did. --dry-run: 30 s per phase, refused under results/. No
other tool imports this module.
"""

import argparse
import statistics
import tempfile
import threading
import time
from functools import partial
from pathlib import Path

from equipoise.results import read_json, write_json
from equipoise.runtime.device import DEVICES
from tools.energy import (
    NOT_APPLICABLE,
    ChipEnergy,
    CounterCheck,
    GpuEnergy,
    battery_moved,
    chip_total,
    no_system_reading,
    nvml_reader,
    read_battery,
    require_no_zeusd,
    system_energy,
)
from tools.measurement import (
    HIGH_WATERMARK_RATIO,
    LOW_WATERMARK_RATIO,
    exit_on_signals,
    thermal_pressure,
)
from tools.v11_budget import heat_soak, machine, measure
from tools.v11_budget.common import (
    add_dry_run_argument,
    add_settle_arguments,
    record_settle,
    settle_for,
)

RECORD = "energy_check.json"
IDLE_SECONDS, LOAD_SECONDS, INTERVAL_SECONDS, DRY_SECONDS = 300.0, 600.0, 30.0, 30.0
IDLE_TOLERANCE = 0.05
"""The largest relative difference of the two idle phases' mean system power (this project's
convention, owner, 2026-12-02)."""
PHASES = ("idle_before", "load", "idle_after")


def phase_system(readings: list[dict]) -> dict:
    """The mean system power of a phase over the telemetry samples published inside it: from the
    first reading after the phase's start that shows a new publication to the phase's last
    reading (Δ AccumulatedSystemLoad / Δ SystemLoadAccumulatorCount, mW), so that no sample
    measured before the phase counts; null with the reason when fewer than two publications fall
    inside it or a reading failed."""
    if readings and all(r.get("reason") == NOT_APPLICABLE for r in readings):
        return {"mean_power_mw": None, "samples": 0, "reason": NOT_APPLICABLE}
    usable = [r for r in readings if not r.get("reason")]
    if len(usable) < 2 or len(usable) < len(readings):
        return {"mean_power_mw": None, "samples": 0,
                "reason": "a telemetry reading failed or too few readings"}  # fmt: skip
    first = usable[0]["SystemLoadAccumulatorCount"]
    later = [r for r in usable if r["SystemLoadAccumulatorCount"] != first]
    if not later:
        return {"mean_power_mw": None, "samples": 0, "reason": "no publication inside the phase"}
    start, end = later[0], usable[-1]
    samples = end["SystemLoadAccumulatorCount"] - start["SystemLoadAccumulatorCount"]
    if samples <= 0:
        return {"mean_power_mw": None, "samples": 0,
                "reason": "one publication inside the phase only"}  # fmt: skip
    mean = (end["AccumulatedSystemLoad"] - start["AccumulatedSystemLoad"]) / samples
    return {"mean_power_mw": mean, "samples": samples, "reason": None}


def phase_chip(intervals: list[dict]) -> dict:
    """The chip's and the GPU's mean power over a phase's intervals (mW): their energy (mJ) over
    their seconds, over the intervals whose chip energy was read; mJ per second is mW, with no
    factor (until 2026-12-03 a factor of 1000 made these figures 1000 times too large)."""
    read = [i for i in intervals if chip_total(i["chip"]) is not None]
    seconds = sum(i["seconds"] for i in read)
    if not read or seconds <= 0:
        return {"chip_mw": None, "gpu_mw": None}
    gpu = [i["chip"]["gpu_mj"] for i in read if i["chip"]["gpu_mj"] is not None]
    return {
        "chip_mw": sum(chip_total(i["chip"]) for i in read) / seconds,
        "gpu_mw": sum(gpu) / seconds if len(gpu) == len(read) else None,
    }


def not_applicable(what: str) -> dict:
    """A check that needs the system's input energy, on a platform without it (CUDA)."""
    return {"passed": None, "reason": f"{NOT_APPLICABLE}: {what}"}


def checks(
    phases: dict, intervals: list[dict], device_type: str = "mps", counter: dict | None = None
) -> dict:
    """The four checks from each phase's means (`phase_system`, `phase_chip`): each with `passed`
    and its numbers; a check whose numbers are missing fails, with the reason. On CUDA the
    system's input energy is not available: the checks that need it report "not applicable on
    this platform" (`passed` null), `load_above_idle` compares the GPU's power alone, and
    `counter_consistent` judges the energy counter against the power polled over the load phase
    (`counter`, `tools.energy.counter_check`)."""
    if device_type == "cuda":
        return cuda_checks(phases, counter)
    system = {p: phases[p]["system"]["mean_power_mw"] for p in PHASES}
    chip = {p: phases[p]["chip"]["chip_mw"] for p in PHASES}
    gpu = {p: phases[p]["chip"]["gpu_mw"] for p in PHASES}
    found = {}
    if None in (system["idle_before"], system["idle_after"]):
        found["idle_agreement"] = {"passed": False, "reason": "an idle phase has no system power"}
    else:
        ratio = system["idle_after"] / system["idle_before"]
        found["idle_agreement"] = {"passed": abs(ratio - 1) <= IDLE_TOLERANCE, "ratio": ratio,
                                   "tolerance": IDLE_TOLERANCE, "reason": None}  # fmt: skip

    def idle(values):
        both = (values["idle_before"], values["idle_after"])
        return None if None in both else statistics.fmean(both)

    system_idle, chip_idle, gpu_idle = idle(system), idle(chip), idle(gpu)
    if None in (system_idle, gpu_idle, system["load"], gpu["load"]):
        found["load_above_idle"] = {"passed": False, "reason": "a phase lacks system or GPU power"}
    else:
        found["load_above_idle"] = {
            "passed": gpu["load"] > gpu_idle and system["load"] > system_idle,
            "gpu_load_mw": gpu["load"], "gpu_idle_mw": gpu_idle,
            "system_load_mw": system["load"], "system_idle_mw": system_idle, "reason": None,
        }  # fmt: skip
    if None in (system_idle, chip_idle, system["load"], chip["load"]):
        found["system_covers_chip"] = {"passed": False,
                                       "reason": "a phase lacks system or chip power"}  # fmt: skip
    else:
        resolution = abs(system["idle_after"] - system["idle_before"])
        system_excess, chip_excess = system["load"] - system_idle, chip["load"] - chip_idle
        found["system_covers_chip"] = {
            "passed": system_excess >= chip_excess - resolution,
            "system_above_idle_mw": system_excess, "chip_above_idle_mw": chip_excess,
            "resolution_mw": resolution, "reason": None,
        }  # fmt: skip
    moved = [i["index"] for i in intervals if i["battery_moved"]]
    found["no_battery_window"] = {"passed": not moved, "intervals": moved,
                                  "reason": None if not moved else "the battery charged or "
                                  "discharged during these intervals"}  # fmt: skip
    return found


def cuda_checks(phases: dict, counter: dict | None) -> dict:
    """The checks on CUDA: the GPU's mean power under load above its idle power (the mean of the
    two idle phases), and the energy counter's difference over the load phase within the
    tolerance of the power integrated over the same span (`counter_consistent`; failed, with
    the reason, when it was not checked); the others need the system's input energy."""
    gpu = {p: phases[p]["chip"]["gpu_mw"] for p in PHASES}
    found = {
        "idle_agreement": not_applicable("the idle phases' system power"),
        "system_covers_chip": not_applicable("the system's power above idle"),
        "no_battery_window": not_applicable("a battery's state"),
    }
    if None in gpu.values():
        found["load_above_idle"] = {"passed": False, "reason": "a phase lacks GPU power"}
    else:
        idle = statistics.fmean((gpu["idle_before"], gpu["idle_after"]))
        found["load_above_idle"] = {
            "passed": gpu["load"] > idle, "gpu_load_mw": gpu["load"], "gpu_idle_mw": idle,
            "reason": f"GPU only; the system's part is {NOT_APPLICABLE}",
        }  # fmt: skip
    if counter is None:
        found["counter_consistent"] = {"passed": False, "reason": "the counter was not checked"}
    else:
        found["counter_consistent"] = {
            "passed": counter["counter_consistent"], "ratio": counter["ratio"],
            "tolerance": counter["tolerance"], "reason": counter["reason"],
        }  # fmt: skip
    return {name: found[name] for name in ("idle_agreement", "load_above_idle",
                                           "system_covers_chip", "no_battery_window",
                                           "counter_consistent")}  # fmt: skip


class VerdictFailed(Exception):
    """A complete energy check whose record's verdict is "failed": its record is written and
    kept, and the command exits `__main__.VERDICT_FAILED`."""


def verdict(found: dict) -> str:
    """ "passed" when every check that applies passed, "failed" otherwise (a check that does not
    apply on this platform, `passed` null, is left out)."""
    return "passed" if all(c["passed"] for c in found.values() if c["passed"] is not None) \
        else "failed"  # fmt: skip


class Recorder:
    """The intervals of one energy check: chip windows, telemetry readings and thermal levels."""

    def __init__(self, interval: float, chip: ChipEnergy | None = None, battery=None,
                 thermal=None, clock=time.monotonic, sleep=time.sleep,
                 thermal_key: str = "thermal_pressure") -> None:  # fmt: skip
        self.interval, self.chip = interval, chip or ChipEnergy()
        self.battery = battery or read_battery
        self.thermal, self.clock, self.sleep = thermal or thermal_pressure, clock, sleep
        self.thermal_key = thermal_key
        self.intervals, self.readings = [], {p: [] for p in PHASES}
        self.begun = clock()
        self.reading, self.key = self.battery(), self.chip.begin()

    def phase(self, name: str, running) -> None:
        """Record intervals of the phase `name` while `running()` is true."""
        self.readings[name].append(self.reading)
        while running():
            start = self.clock()
            self.sleep(max(0.0, self.interval - (self.clock() - start)))
            self.close(name, start)

    def close(self, name: str, start: float) -> None:
        chip = self.chip.end(self.key)
        reading, self.key = self.battery(), self.chip.begin()
        system = system_energy(self.reading, reading)
        moved = None if self.reading.get("reason") or reading.get("reason") \
            else battery_moved(self.reading, reading)  # fmt: skip
        self.intervals.append({
            "index": len(self.intervals), "phase": name, "start_seconds": start - self.begun,
            "seconds": system["seconds"], "chip": chip, "system": system,
            "battery_moved": moved, self.thermal_key: self.thermal(),
        })  # fmt: skip
        self.reading = reading
        self.readings[name].append(reading)

    def summary(self) -> dict:
        return {p: {"system": phase_system(self.readings[p]),
                    "chip": phase_chip([i for i in self.intervals if i["phase"] == p])}
                for p in PHASES}  # fmt: skip


def until(seconds: float, clock=time.monotonic):
    end = clock() + seconds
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
    env = machine.child_environment(args.device, HIGH_WATERMARK_RATIO, LOW_WATERMARK_RATIO)
    sources = {} if kind != "cuda" else {
        "chip": GpuEnergy(machine.device_index(args.device)), "battery": no_system_reading,
    }  # fmt: skip
    recorder = Recorder(min(args.interval_seconds, idle_seconds), **sources,
                        thermal=lambda: machine.thermal(args.device),
                        thermal_key=machine.thermal_key(args.device))  # fmt: skip
    recorder.phase("idle_before", until(idle_seconds))
    workload, logs = {}, tempfile.TemporaryDirectory()
    grid_args.output = Path(logs.name)
    grid_args.soak_window_seconds = load_seconds

    def load() -> None:
        workload.update(heat_soak.soak(grid_args, env, measure.grid(grid_args)))

    thread = threading.Thread(target=load, daemon=True)  # a signal ends this process: the child too
    polling = None if kind != "cuda" else CounterCheck(
        partial(nvml_reader, machine.device_index(args.device)))  # fmt: skip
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
    recorder.phase("idle_after", until(idle_seconds))
    phases = recorder.summary()
    found = checks(phases, recorder.intervals, kind, counter)
    write_json(out / RECORD, {
        "device": kind,
        "phases_seconds": {"idle_before": idle_seconds, "load": load_seconds,
                           "idle_after": idle_seconds},
        "interval_seconds": recorder.interval, "dry": args.dry_run,
        "chip_reason": recorder.chip.reason, "workload": workload, "workload_log": log_lines,
        "intervals": recorder.intervals, "phases": phases, "checks": found,
        "counter_check": counter, "verdict": verdict(found),
    })  # fmt: skip
    for name, check in found.items():
        shown = {True: "passed", False: "FAILED", None: "not applicable"}[check["passed"]]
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
    parser.add_argument("--device", default="mps", choices=list(DEVICES))
    add_settle_arguments(parser)
    add_dry_run_argument(parser)
