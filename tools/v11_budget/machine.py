"""What a Stage 1 timing reads of the machine it runs on (method.md sections 26.10 and 26.12):
the thermal state at the start and end of a timed setting, the environment of a measured child
process, and the record of the machine in memory.json. v1.1 is timed on CUDA only (owner,
2026-12-31); the CPU serves the tests and the computations.

- CUDA: the GPU's temperature, SM clock and clocks event reasons from NVML, thermal slowdown
  among them (`equipoise.runtime.nvml.thermal`, recorded as `gpu_thermal`); the CUDA variables in
  the child's environment, set before Python starts (`equipoise.runtime.device.
  cuda_environment`); and the GPU's memory in memory.json, by the one definition of the
  free memory (`equipoise.runtime.memory.free_memory`, NVML's). NVML creates no CUDA context, so
  the parent leaves all of the GPU's memory to its children.
- The CPU: the same records, each device reading null with its reason.
"""

import json
import os
import subprocess
import sys
import time
from typing import Any

import torch

from equipoise.runtime import nvml
from equipoise.runtime.device import (
    cuda_environment,
    device_settings,
    gpu_identity,
)
from equipoise.runtime.memory import free_memory
from tools.measurement import child_environment as base_environment

Record = dict[str, Any]

THERMAL_KEY = "gpu_thermal"
"""The key of the thermal record in a timing's conditions (`nvml.thermal`)."""


def device_type(device: Any) -> str:
    """The type of a device given by name ("cuda:0", "cpu") or as a torch.device."""
    return str(device).split(":")[0]


def device_index(device: Any) -> int:
    """The CUDA index of a device given by name ("cuda:1") or as a torch.device (0 when none is
    given)."""
    name = str(device)
    return int(name.split(":")[1]) if ":" in name else 0


def thermal(device: Any) -> Record:
    """The thermal state now: NVML's reading of the GPU on CUDA; on the CPU its fields null, with
    the reason (`nvml.not_on`)."""
    if device_type(device) == "cuda":
        return nvml.thermal(device_index(device))
    return nvml.not_on(nvml.THERMAL_FIELDS, device)


def thermal_label(reading: Record) -> str:
    """A short text of a thermal reading (`thermal`, whose fields are `nvml.THERMAL_FIELDS` on
    every device) for the logs: "unknown" where the temperature is null."""
    if reading["temperature_celsius"] is None:
        return "unknown"
    slowdown = " thermal slowdown" if reading["thermal_slowdown"] else (
        " throttled" if reading["throttled"] else "")  # fmt: skip
    return f"{reading['temperature_celsius']} °C{slowdown}"


CLOCK_DROP = 0.05
"""The fall of the SM clock between a timing's start and end, as a fraction of the start, beyond
which the comparisons flag the timing (`clock_drop`; this project's convention, 2027-01-01: half
of C6's 10% floor). On a GeForce GPU the clock, not NVML's slowdown flag, shows heat: GPU Boost
"boosts application performance by increasing GPU core and memory clock rates when sufficient
power and thermal headroom are available" (NVIDIA, "NVIDIA Technologies and GPU Architectures",
GPU Boost), and "If the GPU cannot safely run at the selected clocks, for example due to thermal
or power reasons, it will dynamically lower the clocks" (NVIDIA Developer Blog, "Increase
Performance with GPU Boost and K80 Autoboost", 2014), without raising `thermal_slowdown`
(method.md section 26.12)."""


def clock_drop(readings: Record | None) -> float | None:
    """The fall of the SM clock from a timing's start to its end, (start − end) / start, from its
    thermal readings (`THERMAL_KEY`: "start" and "end"); None where either clock was not read."""
    if not readings:
        return None
    start, end = (readings[edge]["sm_clock_mhz"] for edge in ("start", "end"))
    return None if not start or end is None else (start - end) / start


def clock_label(readings: Record | None) -> str | None:
    """The SM clock at a timing's start and end, "start→end MHz", marked "↓" when it fell by more
    than `CLOCK_DROP`; None where either clock was not read."""
    drop = clock_drop(readings)
    if drop is None:
        return None
    start, end = (readings[edge]["sm_clock_mhz"] for edge in ("start", "end"))
    return f"{start}→{end} MHz" + (" ↓" if drop > CLOCK_DROP else "")


def gpu_uuid(conditions: Record) -> str | None:
    """The UUID of the GPU a timing ran on (`device_settings`'s `gpu_uuid`), None off CUDA."""
    settings = conditions.get("device_settings")
    return settings.get("gpu_uuid") if isinstance(settings, dict) else None


def different_gpus(runs: dict[str, set[str]]) -> str | None:
    """The CRITICAL line of a comparison whose timings ran on more than one GPU (`gpu_uuid`), each
    run named with the UUIDs it holds; None when every timing read ran on one GPU. It is reported
    and the comparison goes on, never refused (owner, 2027-01-01: the benchmark runs on one pod
    without a stop, so the case has not happened; its handling is added only if it does)."""
    if len(set().union(*runs.values())) <= 1:
        return None
    named = "; ".join(f"{run} {', '.join(sorted(uuids)) or 'none read'}"
                      for run, uuids in runs.items())  # fmt: skip
    return f"CRITICAL: timings on different GPUs: {named}"


def child_environment(device: Any) -> dict:
    """The environment of a measured child (`tools.measurement.child_environment`): on CUDA with
    the variables of `equipoise.runtime.device.cuda_environment` set."""
    if device_type(device) != "cuda":
        return base_environment()
    return {**base_environment(), **cuda_environment()}


def memory_record(device: Any, timeout: float) -> Record:
    """memory.json of a new measurement: the date, the device type, the device's memory
    (`runtime.memory.free_memory`: NVML's total, free and used memory on CUDA, null with the
    reason on the CPU), the load and the time limit."""
    return {
        "date": time.strftime("%Y-%m-%d"),
        "device": device_type(device),
        "gpu_memory": free_memory(device),
        "loadavg": " ".join(f"{x:.2f}" for x in os.getloadavg()),
        "timeout_seconds": timeout,
    }


def check_resume(recorded: Record, device: Any) -> None:
    """ValueError unless a measurement resumed from `recorded` (memory.json) runs on the device
    type that wrote it: a directory of one platform is never resumed on another."""
    kind = device_type(device)
    if recorded.get("device") != kind:
        raise ValueError(
            f"memory.json records a measurement on {recorded.get('device')!r}, not {kind!r}: "
            "another platform measures into a directory of its own"
        )


GPU_PROBE = (
    "import json, sys; from tools.v11_budget.machine import probed_gpu; "
    "print(json.dumps(probed_gpu(int(sys.argv[1]))))"
)
"""The child that reads the GPU's identity for the invocation's record (`invocation_gpu`)."""


def probed_gpu(index: int) -> dict | None:
    """In the probe's own process: the identity of the CUDA device `index`, by the one rule of
    every record (`runtime.device.gpu_identity` of `device_settings`)."""
    return gpu_identity(device_settings(torch.device("cuda", index)))


def invocation_gpu(index: int, run=subprocess.run) -> dict | None:
    """The identity of the CUDA device `index`, read in a child process (`GPU_PROBE`) that exits
    before the invocation starts: the SM count and the compute capability need a CUDA context,
    and the parent leaves the GPU to its children."""
    done = run([sys.executable, "-c", GPU_PROBE, str(index)], capture_output=True, text=True,
               check=True)  # fmt: skip
    return json.loads(done.stdout.splitlines()[-1])


def invocation_platform(device: Any, gpu=invocation_gpu) -> dict:
    """The platform a Stage 1 invocation runs on, recorded in command.json (`common.begin`) and
    compared with the directory's live invocations (`runtime.device.platform_differences`): the
    torch version, the device type and, on CUDA, the GPU's identity (`runtime.device.
    gpu_identity`: name, SM count, compute capability, CUDA and cuDNN; owner, 2026-12-03, the
    same GPU model on any host). The UUID and the driver are in every timing's record
    (`device_settings` in its conditions), never compared. A subcommand without a device runs on
    the CPU."""
    kind = device_type(device)
    found = gpu(device_index(device)) if kind == "cuda" else None
    return {"torch": torch.__version__, "device_type": kind, "gpu": found}
