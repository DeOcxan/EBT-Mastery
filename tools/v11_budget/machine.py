"""What a Stage 1 timing reads of the machine it runs on, by device type (method.md sections 26.10
and 26.12): the thermal state at the start and end of a timed setting, the environment of a
measured child process, and the record of the machine in memory.json.

- MPS (and the CPU, as before): the macOS thermal pressure level (`tools.measurement.
  thermal_pressure`, recorded as `thermal_pressure`), the MPS memory limits in the child's
  environment (`tools.measurement.measurement_environment`), and the free memory of macOS
  (`tools.measurement.free_memory`) with both watermark ratios in memory.json. A resumed
  measurement keeps its ratios (`tools.measurement.check_watermarks`).
- CUDA: the GPU's temperature, SM clock and clocks event reasons from NVML, thermal slowdown
  among them (`equipoise.runtime.nvml.thermal`, recorded as `gpu_thermal`);
  CUBLAS_WORKSPACE_CONFIG=:4096:8 in the child's environment, set before Python starts as the
  MPS limits are (`equipoise.runtime.device`), and no MPS limit; and the GPU's memory from NVML
  in memory.json. NVML creates no CUDA context, so the parent leaves all of the GPU's memory to
  its children.

The MPS-only code (watermarks, macOS memory, thermal pressure) runs only for MPS and the CPU,
the CUDA-only code only for CUDA. A record of one platform is never resumed on the other.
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
    CUBLAS_WORKSPACE,
    CUBLAS_WORKSPACE_VARIABLE,
    device_settings,
    gpu_identity,
)
from tools.measurement import (
    PARENT_VARIABLE,
    check_watermarks,
    free_memory,
    measurement_environment,
    thermal_pressure,
)

Record = dict[str, Any]

THERMAL_KEYS = {"cuda": "gpu_thermal"}
"""The key of the thermal record in a timing's conditions, by device type; `thermal_pressure`
for the others."""


def device_type(device: Any) -> str:
    """The type of a device given by name ("cuda:0", "mps") or as a torch.device."""
    return str(device).split(":")[0]


def device_index(device: Any) -> int:
    """The CUDA index of a device given by name ("cuda:1") or as a torch.device (0 when none is
    given)."""
    name = str(device)
    return int(name.split(":")[1]) if ":" in name else 0


def thermal_key(device: Any) -> str:
    return THERMAL_KEYS.get(device_type(device), "thermal_pressure")


def thermal(device: Any) -> Record:
    """The thermal state now: NVML's reading of the GPU on CUDA, the macOS thermal pressure
    level otherwise; null figures with the reason where it cannot be read."""
    if device_type(device) == "cuda":
        return nvml.thermal(device_index(device))
    return thermal_pressure()


def thermal_label(reading: Record) -> str:
    """A short text of a thermal reading for the logs."""
    if "temperature_celsius" in reading:
        if reading["temperature_celsius"] is None:
            return "unknown"
        slowdown = " thermal slowdown" if reading["thermal_slowdown"] else (
            " throttled" if reading["throttled"] else "")  # fmt: skip
        return f"{reading['temperature_celsius']} °C{slowdown}"
    return str(reading.get("name"))


def child_environment(device: Any, high_watermark_ratio: str, low_watermark_ratio: str) -> dict:
    """The environment of a measured child: the MPS limits for MPS and the CPU, as before; on
    CUDA this process's environment without bytecode files, with its PID as the child's parent
    and CUBLAS_WORKSPACE_CONFIG set, and without the MPS limits."""
    if device_type(device) != "cuda":
        return measurement_environment(high_watermark_ratio, low_watermark_ratio)
    found = os.environ.get(CUBLAS_WORKSPACE_VARIABLE, CUBLAS_WORKSPACE)
    if found != CUBLAS_WORKSPACE:
        raise ValueError(
            f"{CUBLAS_WORKSPACE_VARIABLE}={found!r}; this project runs with {CUBLAS_WORKSPACE!r}"
        )
    return dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        **{CUBLAS_WORKSPACE_VARIABLE: CUBLAS_WORKSPACE, PARENT_VARIABLE: str(os.getpid())},
    )


def memory_record(device: Any, timeout: float, high: str, low: str) -> Record:
    """memory.json of a new measurement: on MPS and the CPU macOS's free memory, the time limit
    and both watermark ratios, as before; on CUDA the date, the load, the GPU's memory from NVML
    and the time limit."""
    if device_type(device) != "cuda":
        return {**free_memory(), "timeout_seconds": timeout, "high_watermark_ratio": high,
                "low_watermark_ratio": low}  # fmt: skip
    return {
        "date": time.strftime("%Y-%m-%d"),
        "device": "cuda",
        "gpu_memory": nvml.memory(device_index(device)),
        "loadavg": " ".join(f"{x:.2f}" for x in os.getloadavg()),
        "timeout_seconds": timeout,
    }


def check_resume(recorded: Record, device: Any, high: str, low: str) -> None:
    """ValueError unless a measurement resumed from `recorded` (memory.json) runs on the same
    platform and, on MPS, with the same watermark ratios."""
    cuda = device_type(device) == "cuda"
    if recorded.get("device") == "cuda" and not cuda:
        raise ValueError("memory.json records a CUDA measurement: resume it with --device cuda")
    if recorded.get("device") != "cuda" and cuda:
        raise ValueError(
            "memory.json records an MPS measurement: a CUDA measurement goes into its own directory"
        )
    if not cuda:
        check_watermarks(recorded, high, low)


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
