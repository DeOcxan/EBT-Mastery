"""Energy of a time window on Apple silicon without elevated rights (design.md section 4.9, item 23,
option 3; owner, 2026-12-02; docs/method.md section 26.11).

Two sources, read independently:

- the chip (`ChipEnergy`), the main source: the energy of the CPU, GPU, ANE and DRAM over a window,
  from the IOReport "Energy Model" counters through zeus-apple-silicon (ML.ENERGY's Zeus;
  `begin_window` / `end_window`, in mJ, no sudo). Zeus calls them "believed to be model-based
  estimates", and windows under about 10 ms are dominated by quantization. A component the
  hardware does not expose is None;
- the system (`system_energy`), the cross-check: the input power the machine's power telemetry
  reports in the I/O registry (`ioreg -rw0 -c AppleSmartBattery`, PowerTelemetryData), whose
  accumulators give the mean system load over a window: Δ AccumulatedSystemLoad /
  Δ SystemLoadAccumulatorCount (mW), times the window's seconds. It covers the whole machine
  (display, SSD, fans, power conversion), as MLPerf Power measures the full system. These keys
  are not API (Apple's developer forums, thread 725464), so they are read as found and their
  absence is recorded. A window during which the battery charged or discharged (IsCharging, a
  non-zero BatteryPower or a growing BatteryPowerAccumulatorCount at either end, or no external
  power) does not give the system's consumption: its system figure is marked invalid, never used.

On CUDA (method.md section 26.11) the main source is the GPU's energy from NVML's cumulative
energy counter through Zeus (`GpuEnergy`), and the system's input energy is not available: its
figure is null, "not applicable on this platform" (`no_system_reading`).

Where a source cannot be read its figure is null with the reason. No module of the package and no
other tool imports this module: the fingerprints of the timing tools do not cover it.
"""

import itertools
import os
import re
import statistics
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from equipoise.runtime import nvml

Record = dict[str, Any]

CHIP_FIELDS = {"cpu_mj": "cpu_total_mj", "gpu_mj": "gpu_mj", "ane_mj": "ane_mj",
               "dram_mj": "dram_mj"}  # fmt: skip
"""The chip components recorded, by their name here and in zeus-apple-silicon's
AppleEnergyMetrics; CPU is the whole CPU (both clusters with their managers)."""
IOREG = ["ioreg", "-rw0", "-c", "AppleSmartBattery"]
TELEMETRY = (
    "AccumulatedSystemLoad", "SystemLoadAccumulatorCount", "SystemLoad", "SystemPowerIn",
    "SystemVoltageIn", "SystemCurrentIn", "BatteryPower", "AccumulatedBatteryPower",
    "BatteryPowerAccumulatorCount",
)  # fmt: skip
"""The PowerTelemetryData fields read (mW, mV, mA, and their accumulators)."""


class ChipEnergy:
    """Windows of chip energy through zeus-apple-silicon; `reason` is set, and every window null,
    where it cannot be loaded."""

    def __init__(self, monitor: Callable[[], Any] | None = None) -> None:
        self.reason, self.monitor, self.count = None, None, 0
        try:
            if monitor is None:
                from zeus_apple_silicon import AppleEnergyMonitor as monitor
            self.monitor = monitor()
        except Exception as error:  # ImportError, or no IOReport on this machine
            self.reason = f"zeus-apple-silicon unavailable: {type(error).__name__}: {error}"

    def begin(self) -> str | None:
        """Start a window; its key, None if the chip cannot be read."""
        if self.monitor is None:
            return None
        self.count += 1
        key = f"window {self.count}"
        try:
            self.monitor.begin_window(key)
        except Exception as error:
            self.reason = f"begin_window failed: {error}"
            return None
        return key

    def end(self, key: str | None) -> Record:
        """The energy of the window `key` by component (mJ, None where not exposed), or null
        figures with the reason."""
        if key is None:
            return {**dict.fromkeys(CHIP_FIELDS), "reason": self.reason or "no window"}
        try:
            metrics = self.monitor.end_window(key)
        except Exception as error:
            return {**dict.fromkeys(CHIP_FIELDS), "reason": f"end_window failed: {error}"}
        values = {name: getattr(metrics, field, None) for name, field in CHIP_FIELDS.items()}
        return {**{k: None if v is None else int(v) for k, v in values.items()}, "reason": None}


def chip_total(record: Record) -> float | None:
    """The chip energy of a window over its exposed components (mJ); None if none is."""
    values = [record[name] for name in CHIP_FIELDS if record.get(name) is not None]
    return float(sum(values)) if values else None


def parse_battery(text: str) -> Record:
    """The PowerTelemetryData fields (TELEMETRY) and the battery state (ExternalConnected,
    IsCharging) from the output of `ioreg -rw0 -c AppleSmartBattery`; a field not found is None."""
    found = re.search(r'"PowerTelemetryData" = \{([^}]*)\}', text)
    telemetry = dict(re.findall(r'"(\w+)"=(-?\d+)', found.group(1))) if found else {}
    state = {}
    for name in ("ExternalConnected", "IsCharging"):
        match = re.search(rf'"{name}" = (Yes|No)', text)
        state[name] = None if match is None else match.group(1) == "Yes"
    return {**{name: None if name not in telemetry else int(telemetry[name])
               for name in TELEMETRY}, **state}  # fmt: skip


def read_battery(run: Callable[[list[str]], str] | None = None) -> Record:
    """One reading of the power telemetry now, with the monotonic time; `reason` says why it is
    empty where it cannot be read."""
    run = run or (lambda command: subprocess.run(command, capture_output=True, text=True).stdout)
    now = time.monotonic()
    try:
        text = run(IOREG)
    except (FileNotFoundError, OSError) as error:
        return {"time": now, "reason": f"ioreg not run: {error}"}
    reading = parse_battery(text)
    missing = [k for k in ("AccumulatedSystemLoad", "SystemLoadAccumulatorCount")
               if reading[k] is None]  # fmt: skip
    reason = f"no PowerTelemetryData {', '.join(missing)} in ioreg" if missing else None
    return {"time": now, **reading, "reason": reason}


def battery_state(reading: Record) -> Record:
    """The battery state of one reading: external power, charging, battery power (mW)."""
    return {"external_connected": reading.get("ExternalConnected"),
            "is_charging": reading.get("IsCharging"),
            "battery_power_mw": reading.get("BatteryPower")}  # fmt: skip


def battery_moved(start: Record, end: Record) -> str | None:
    """Why the battery charged or discharged during the window, None if it did not."""
    for edge, reading in (("start", start), ("end", end)):
        if reading.get("ExternalConnected") is False:
            return f"no external power at the {edge}"
        if reading.get("IsCharging"):
            return f"charging at the {edge}"
        if reading.get("BatteryPower"):
            return f"battery power {reading['BatteryPower']} mW at the {edge}"
    counts = (start.get("BatteryPowerAccumulatorCount"), end.get("BatteryPowerAccumulatorCount"))
    if None not in counts and counts[1] != counts[0]:
        return "the battery power accumulator grew during the window"
    return None


def system_energy(start: Record, end: Record) -> Record:
    """The system energy of the window between two readings (`read_battery`): the mean system
    load (Δ AccumulatedSystemLoad / Δ SystemLoadAccumulatorCount, mW) times the seconds between
    them; the telemetry samples in the window; `valid` False, with the reason, when the battery
    charged or discharged (`battery_moved`) or the figure cannot be formed."""
    seconds = end["time"] - start["time"]
    record = {"seconds": seconds, "samples": None, "mean_power_mw": None, "energy_mj": None,
              "valid": False, "reason": None,
              "battery": {"start": battery_state(start), "end": battery_state(end)}}  # fmt: skip
    for reading in (start, end):
        if reading.get("reason"):
            record["reason"] = reading["reason"]
            return record
    samples = end["SystemLoadAccumulatorCount"] - start["SystemLoadAccumulatorCount"]
    record["samples"] = samples
    if samples <= 0:
        record["reason"] = "no telemetry sample in the window"
        return record
    mean = (end["AccumulatedSystemLoad"] - start["AccumulatedSystemLoad"]) / samples
    record["mean_power_mw"], record["energy_mj"] = mean, mean * seconds
    moved = battery_moved(start, end)
    record["valid"], record["reason"] = moved is None, moved
    return record


NOT_APPLICABLE = "not applicable on this platform"
"""The reason of every system figure on CUDA: the power telemetry of the I/O registry is a Mac's;
a rented GPU's host has no reading of its input energy available to this project."""


class GpuEnergy:
    """Windows of an NVIDIA GPU's energy on CUDA (method.md section 26.11): the difference of NVML's
    cumulative energy counter (`nvmlDeviceGetTotalEnergyConsumption`, mJ since the driver was
    loaded) at the window's ends, read through Zeus (ML.ENERGY; `zeus.device.gpu.get_gpus`, whose
    index follows CUDA_VISIBLE_DEVICES), never instantaneous power: sampled power readings cover
    only part of the runtime (Yang et al., "Part-time Power Measurements: nvidia-smi's Lack of
    Attention", arXiv:2312.02741: on A100 and H100 about 25%). Zeus's own `ZeusMonitor` would
    poll power on a GPU without the counter; here a GPU without it (`supports_get_total_energy_
    consumption` false) records null figures with the reason. The record has the fields of the
    chip's (`CHIP_FIELDS`), the GPU's alone filled, so `chip_total` is the GPU's energy."""

    def __init__(
        self,
        index: int = 0,
        gpus: Callable[[], Any] | None = None,
        count: Callable[[], int] = nvml.gpu_count,
    ) -> None:
        """`gpus` returns Zeus's GPUs (`zeus.device.gpu.get_gpus`), `count` the machine's GPUs
        (NVML's): with more than one, CUDA_DEVICE_ORDER=PCI_BUS_ID is required, so that Zeus,
        which follows CUDA's numbering, and NVML name the same GPU (`nvml.require_pci_order`)."""
        self.index, self.reason, self.gpus = index, None, None
        try:
            if gpus is None:
                from zeus.device.gpu import get_gpus as gpus
            nvml.require_pci_order(count())
            found = gpus()
            if not found.supports_get_total_energy_consumption(index):
                raise RuntimeError(
                    "the driver does not expose NVML's cumulative energy counter "
                    "(nvmlDeviceGetTotalEnergyConsumption); instantaneous power is not used"
                )
            self.gpus = found
        except Exception as error:  # ImportError, no NVML, no counter
            self.reason = f"GPU energy unavailable: {type(error).__name__}: {error}"

    def begin(self) -> int | None:
        """Start a window: the counter now (mJ), None if it cannot be read."""
        if self.gpus is None:
            return None
        try:
            return int(self.gpus.get_total_energy_consumption(self.index))
        except Exception as error:
            self.reason = f"get_total_energy_consumption failed: {error}"
            return None

    def end(self, start: int | None) -> Record:
        """The GPU's energy since `start` (mJ), or null figures with the reason."""
        empty = dict.fromkeys(CHIP_FIELDS)
        if start is None:
            return {**empty, "reason": self.reason or "no window"}
        try:
            now = int(self.gpus.get_total_energy_consumption(self.index))
        except Exception as error:
            return {**empty, "reason": f"get_total_energy_consumption failed: {error}"}
        return {**empty, "gpu_mj": now - start, "reason": None}


ZEUSD_VARIABLES = ("ZEUSD_SOCK_PATH", "ZEUSD_HOST_PORT")
"""The variables with which Zeus 0.17.0 reads the GPU through its daemon, zeusd: `ZeusdConfig.
from_env` "Tries `ZEUSD_SOCK_PATH` (UDS) first, then `ZEUSD_HOST_PORT` (TCP)." (`zeus/utils/
zeusd.py`), and its NVIDIA GPU "will automatically use `ZeusdNVIDIAGPU` if `ZEUSD_SOCK_PATH` is
set" (`zeus/device/gpu/nvidia.py`). The energy check reads NVML in its own process, so either is
refused (`require_no_zeusd`)."""


def require_no_zeusd(environ=os.environ) -> None:
    """RuntimeError naming each of `ZEUSD_VARIABLES` that is set: the GPU's energy is read
    through NVML in this process, never through Zeus's daemon."""
    found = [f"{name}={environ[name]!r}" for name in ZEUSD_VARIABLES if name in environ]
    if found:
        raise RuntimeError(
            f"{', '.join(found)} set: Zeus would read the GPU through zeusd; unset it"
        )


POWER_ACCURACY = 0.05
"""The tolerance of `counter_consistent`: the one accuracy NVML documents for
`nvmlDeviceGetPowerUsage`, "On Fermi and Kepler GPUs the reading is accurate to within +/- 5% of
current power draw. On Ampere (except GA100) or newer GPUs, the API returns power averaged over 1
sec interval. On GA100 and older architectures, instantaneous power is returned." (NVML API
Reference, Device Queries). NVML states no accuracy for newer GPUs; ±5% is taken as theirs, and
on an RTX 4090 each reading is a 1 s average, whose lag over a load of minutes is far below it."""
POWER_POLL_SECONDS = 0.1
"""The interval at which the power is polled over the load phase to be integrated
(`CounterCheck`)."""
UPDATE_POLL_SECONDS, UPDATE_SECONDS = 0.005, 5.0
"""The counter is polled every 5 ms for the first 5 s of the load phase to find its update
period."""


@contextmanager
def nvml_reader(
    cuda_index: int, module: Callable[[], Any] = nvml.load
) -> Iterator[Callable[[], tuple[float, int, int]]]:
    """NVML on the CUDA device `cuda_index` for the block, yielding `read()`: the monotonic time,
    the power now (mW, `nvmlDeviceGetPowerUsage`) and the cumulative energy counter (mJ,
    `nvmlDeviceGetTotalEnergyConsumption`, "total energy consumption for this GPU in millijoules
    (mJ) since the driver was last reloaded", NVML API Reference)."""
    with nvml.session(module) as found:
        device = nvml.handle(found, cuda_index)

        def read() -> tuple[float, int, int]:
            return (time.monotonic(), int(found.nvmlDeviceGetPowerUsage(device)),
                    int(found.nvmlDeviceGetTotalEnergyConsumption(device)))  # fmt: skip

        yield read


def update_period(samples: list[tuple[float, int, int]]) -> float | None:
    """The median interval (s) between the reads at which the counter changed; None with fewer
    than two changes."""
    changes = [t for (_, _, before), (t, _, c) in itertools.pairwise(samples) if c != before]
    gaps = [b - a for a, b in itertools.pairwise(changes)]
    return statistics.median(gaps) if gaps else None


def integrated_power(samples: list[tuple[float, int, int]]) -> float:
    """The energy (mJ) of the power readings (mW) over their times (s), by the trapezoid rule."""
    return sum((t1 - t0) * (p0 + p1) / 2
               for (t0, p0, _), (t1, p1, _) in itertools.pairwise(samples))  # fmt: skip


def counter_check(samples: list[tuple[float, int, int]], update: list[tuple[float, int, int]],
                  tolerance: float = POWER_ACCURACY) -> Record:  # fmt: skip
    """The check of the counter against the power polled over the same span (method.md section
    26.11): the counter's difference over the integrated power, `counter_consistent` when the
    ratio is within `tolerance` of 1, and the counter's update period from the fast polls
    (`update`); not consistent, with the reason, when there are too few readings."""
    record = {"polls": len(samples), "poll_seconds": POWER_POLL_SECONDS, "tolerance": tolerance,
              "update_period_seconds": update_period(update), "update_polls": len(update),
              "counter_mj": None, "integrated_power_mj": None, "ratio": None,
              "counter_consistent": False, "reason": None}  # fmt: skip
    if len(samples) < 2:
        return {**record, "reason": "fewer than two power readings over the load phase"}
    counter, integrated = samples[-1][2] - samples[0][2], integrated_power(samples)
    record.update(counter_mj=counter, integrated_power_mj=integrated)
    if integrated <= 0:
        return {**record, "reason": "no power integrated over the load phase"}
    ratio = counter / integrated
    return {**record, "ratio": ratio, "counter_consistent": abs(ratio - 1) <= tolerance}


class CounterCheck:
    """Polls a GPU in a thread (`run`) over the energy check's load phase: from the start of the
    workload's child process, its start-up included, to its end (`stop`, once the child has
    ended). The counter every `UPDATE_POLL_SECONDS` for the first `UPDATE_SECONDS`, then the
    power and the counter every `POWER_POLL_SECONDS` until `stop`. The span is not all under
    load, and the ratio is still valid: the counter's difference and the integrated power are
    taken over the same polls, the same span, whatever the GPU did in it. `result` is
    `counter_check` of the polls, or not consistent with the reason where a poll raised: any
    exception ends the thread (one in a thread is otherwise lost and would leave a partial span
    to be judged), is recorded with its type and message, and no ratio of a partial span is
    judged."""

    def __init__(self, reader: Callable[[], Any], sleep: Callable[[float], None] = time.sleep):
        """`reader()` opens the readings (`nvml_reader` of the GPU)."""
        self.reader, self.sleep = reader, sleep
        self.update, self.samples, self.failure = [], [], None
        self.stopped = threading.Event()

    def run(self) -> None:
        try:
            with self.reader() as read:
                first = read()
                self.update.append(first)
                while not self.stopped.is_set() and self.update[-1][0] - first[0] < UPDATE_SECONDS:
                    self.sleep(UPDATE_POLL_SECONDS)
                    self.update.append(read())
                self.samples.append(read())
                while not self.stopped.is_set():
                    self.sleep(POWER_POLL_SECONDS)
                    self.samples.append(read())
                self.samples.append(read())
        except Exception as error:  # any: the span is partial, whatever ended it
            self.failure = f"{type(error).__name__}: {error}"

    def stop(self) -> None:
        self.stopped.set()

    def result(self) -> Record:
        found = counter_check(self.samples, self.update)
        if self.failure is not None:
            return {**found, "counter_consistent": False, "reason": self.failure}
        return found


def no_system_reading() -> Record:
    """The system reading on CUDA: none, with the reason (`NOT_APPLICABLE`)."""
    return {"time": time.monotonic(), "reason": NOT_APPLICABLE}
