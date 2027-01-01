"""Energy of a time window on an NVIDIA GPU (design.md section 4.9, item 23; docs/method.md
section 26.11): the difference of NVML's cumulative energy counter at the window's ends
(`GpuEnergy`), and the check of that counter against the power polled over the same span
(`CounterCheck`). v1.1 is measured on CUDA only (owner, 2026-12-31). Where the GPU cannot be read
its figure is null with the reason. No module of the package imports this module.
"""

import itertools
import os
import statistics
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from equipoise.runtime import nvml

Record = dict[str, Any]


class GpuEnergy:
    """Windows of an NVIDIA GPU's energy on CUDA (method.md section 26.11): the difference of NVML's
    cumulative energy counter (`nvmlDeviceGetTotalEnergyConsumption`, mJ since the driver was
    loaded) at the window's ends, read through Zeus (ML.ENERGY; `zeus.device.gpu.get_gpus`, whose
    index follows CUDA_VISIBLE_DEVICES), never instantaneous power: sampled power readings cover
    only part of the runtime (Yang et al., "Part-time Power Measurements: nvidia-smi's Lack of
    Attention", arXiv:2312.02741: on A100 and H100 about 25%). Zeus's own `ZeusMonitor` would
    poll power on a GPU without the counter; here a GPU without it (`supports_get_total_energy_
    consumption` false) records null figures with the reason. The record is the GPU's energy in mJ
    (`gpu_mj`) and the reason it is null."""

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
        if start is None:
            return {"gpu_mj": None, "reason": self.reason or "no window"}
        try:
            now = int(self.gpus.get_total_energy_consumption(self.index))
        except Exception as error:
            return {"gpu_mj": None, "reason": f"get_total_energy_consumption failed: {error}"}
        return {"gpu_mj": now - start, "reason": None}


class NoGpuEnergy:
    """The GPU-energy reader of a device that is no NVIDIA GPU (the CPU, for the tests): every
    window null with the reason, as `machine.thermal` reads the CPU, so that no run on the CPU
    records GPU 0's counter."""

    def __init__(self, device) -> None:
        self.reason = f"read on CUDA only, not on {device}"

    def begin(self) -> None:
        return None

    def end(self, start) -> Record:
        return {"gpu_mj": None, "reason": self.reason}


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
