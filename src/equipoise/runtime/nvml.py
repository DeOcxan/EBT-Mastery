"""Readings of an NVIDIA GPU through NVML (nvidia-ml-py, imported as `pynvml`), for the stamp of a
CUDA run (`device.device_settings`) and the conditions of a timing on CUDA (method.md section
26.12): the GPU's name, the driver version, the enforced power limit, the memory, the
temperature, the SM clock and the clocks event reasons (thermal slowdown among them).

nvidia-ml-py is the optional extra `cuda` and is imported only when a reading is made, so that the
package runs without it on the CPU (and v1.0 on MPS). NVML creates no CUDA context, so a process
that must leave the GPU's memory to its children (`tools.v11_budget.measure`) can read it. A reading
that cannot be made is null with its reason, never a default value: a whole reading when NVML
cannot be read (`NvmlUnavailable`, in `reason`), one field when that field cannot
(`read_fields`, in `unread`).

NVML numbers the GPUs in PCI bus order, CUDA by default fastest first, and CUDA_VISIBLE_DEVICES
renumbers what CUDA sees. `nvml_index` maps the CUDA device index to NVML's through
CUDA_VISIBLE_DEVICES (indices or UUIDs), and on a machine with more than one GPU, however many
are visible, it requires CUDA_DEVICE_ORDER=PCI_BUS_ID (`require_pci_order`), so that both name the
same GPU; a machine with one GPU needs neither.
"""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

Record = dict[str, Any]

CLOCKS_EVENT_REASONS = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
    0x200: "board_limit",
    0x400: "reliability",
}
"""The bits of NVML's clocks event reasons, by the name recorded: nvidia-ml-py 13.615.71's
`nvmlClocksEventReason*` constants, and for 0x200 and 0x400, which it names only under the older
prefix, `nvmlClocksThrottleReasonBoardLimit` and `nvmlClocksThrottleReasonReliability`."""
THERMAL_SLOWDOWN = 0x20 | 0x40
"""nvmlClocksEventReasonSwThermalSlowdown | nvmlClocksEventReasonHwThermalSlowdown."""


class NvmlUnavailable(Exception):
    """NVML cannot be read here; the message says why."""


def load() -> Any:
    """The `pynvml` module; NvmlUnavailable if nvidia-ml-py is not installed."""
    try:
        import pynvml
    except ImportError as error:
        raise NvmlUnavailable(f"nvidia-ml-py not installed (the extra `cuda`): {error}") from None
    return pynvml


@contextmanager
def session(module: Callable[[], Any] = load) -> Iterator[Any]:
    """NVML initialized for the block, shut down after it; NvmlUnavailable on an NVML error
    (`pynvml.NVMLError`, a function this driver lacks among them), from `nvmlInit`, the block or
    `nvmlShutdown`, never the raw error. Any other error propagates."""
    nvml = module()
    try:
        nvml.nvmlInit()
    except nvml.NVMLError as error:
        raise NvmlUnavailable(f"nvmlInit failed: {error}") from None
    failure = None
    try:
        yield nvml
    except nvml.NVMLError as error:
        failure = NvmlUnavailable(f"{type(error).__name__}: {error}")
    finally:
        try:
            nvml.nvmlShutdown()
        except nvml.NVMLError as error:
            failure = failure or NvmlUnavailable(f"nvmlShutdown failed: {error}")
    if failure is not None:
        raise failure


def read_fields(nvml: Any, reads: dict[str, Callable[[], Any]]) -> Record:
    """Each field of `reads` read in its own try: its value, or null with its reason in `unread`
    (a field the GPU does not support, NVML_ERROR_NOT_SUPPORTED, among them), so that one field
    that cannot be read does not lose the others."""
    record, unread = {}, {}
    for name, read in reads.items():
        try:
            record[name] = read()
        except nvml.NVMLError as error:
            record[name], unread[name] = None, f"{type(error).__name__}: {error}"
    return {**record, "unread": unread}


def unavailable(fields: tuple[str, ...], error: NvmlUnavailable) -> Record:
    """A reading of `fields` where NVML cannot be read at all: every field null, the reason."""
    return {**dict.fromkeys(fields), "unread": {}, "reason": str(error)}


def not_on(fields: tuple[str, ...], device: Any) -> Record:
    """A reading of `fields` on a device that is no NVIDIA GPU: every field null, the reason."""
    return unavailable(fields, NvmlUnavailable(f"read on CUDA only, not on {device}"))


def text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def gpu_count(module: Callable[[], Any] = load) -> int:
    """The GPUs of the machine, as NVML counts them; NvmlUnavailable where it cannot."""
    with session(module) as nvml:
        return int(nvml.nvmlDeviceGetCount())


def require_pci_order(count: int, environ=os.environ) -> None:
    """NvmlUnavailable unless CUDA_DEVICE_ORDER=PCI_BUS_ID on a machine with more than one GPU
    (`count`, NVML's): CUDA numbers its devices fastest first by default and NVML in PCI bus
    order, so that with two GPUs CUDA_VISIBLE_DEVICES=1 may name another GPU in each; one GPU
    needs nothing."""
    if count > 1 and environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise NvmlUnavailable(
            f"{count} GPUs in the machine and CUDA_DEVICE_ORDER is not PCI_BUS_ID: CUDA's and "
            "NVML's indices may name different GPUs; set CUDA_DEVICE_ORDER=PCI_BUS_ID"
        )


def nvml_index(cuda_index: int, count: int, environ=os.environ) -> int | str:
    """The NVML index (or UUID) of the CUDA device `cuda_index`, `count` GPUs being in the
    machine (module docstring; `require_pci_order`)."""
    require_pci_order(count, environ)
    visible = environ.get("CUDA_VISIBLE_DEVICES")
    entries = None if visible is None else [e.strip() for e in visible.split(",") if e.strip()]
    if entries is None:
        return cuda_index
    if not 0 <= cuda_index < len(entries):
        raise NvmlUnavailable(f"CUDA device {cuda_index} not in CUDA_VISIBLE_DEVICES={visible}")
    entry = entries[cuda_index]
    return entry if not entry.lstrip("-").isdigit() else int(entry)


def handle(nvml: Any, cuda_index: int, environ=os.environ) -> Any:
    """The NVML handle of the CUDA device `cuda_index`."""
    found = nvml_index(cuda_index, nvml.nvmlDeviceGetCount(), environ)
    if isinstance(found, str):
        return nvml.nvmlDeviceGetHandleByUUID(found)
    return nvml.nvmlDeviceGetHandleByIndex(found)


def event_reasons(nvml: Any, device: Any) -> int:
    """The current clocks event reasons (`nvmlDeviceGetCurrentClocksEventReasons`, or its older
    name `nvmlDeviceGetCurrentClocksThrottleReasons`)."""
    read = getattr(nvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
    if read is None:
        read = nvml.nvmlDeviceGetCurrentClocksThrottleReasons
    return int(read(device))


def stamp(cuda_index: int = 0, module: Callable[[], Any] = load) -> Record:
    """The GPU's name, UUID, the driver version, the enforced power limit (W) and the total
    memory (bytes), each read on its own (`read_fields`), or null figures with the reason."""
    try:
        with session(module) as nvml:
            device = handle(nvml, cuda_index)
            return {**read_fields(nvml, {
                "name": lambda: text(nvml.nvmlDeviceGetName(device)),
                "uuid": lambda: text(nvml.nvmlDeviceGetUUID(device)),
                "driver": lambda: text(nvml.nvmlSystemGetDriverVersion()),
                "power_limit_watts": lambda: nvml.nvmlDeviceGetEnforcedPowerLimit(device) / 1000,
                "memory_total_bytes": lambda: int(nvml.nvmlDeviceGetMemoryInfo(device).total),
            }), "reason": None}  # fmt: skip
    except NvmlUnavailable as error:
        return unavailable(STAMP_FIELDS, error)


STAMP_FIELDS = ("name", "uuid", "driver", "power_limit_watts", "memory_total_bytes")
THERMAL_FIELDS = ("temperature_celsius", "sm_clock_mhz", "clocks_event_reasons",
                  "thermal_slowdown", "throttled")  # fmt: skip
GPU_IDLE = 0x1
"""nvmlClocksEventReasonGpuIdle: "Nothing is running on the GPU and the clocks are dropping to
Idle state" (NVML API reference), the one reason that does not slow a running workload."""


def temperature(nvml: Any, device: Any) -> int:
    """The GPU's temperature (°C) through `nvmlDeviceGetTemperatureV`; NVML's reference marks the
    older `nvmlDeviceGetTemperature` deprecated."""
    return int(nvml.nvmlDeviceGetTemperatureV(device, nvml.NVML_TEMPERATURE_GPU))


def reason_fields(reasons: int | None) -> Record:
    """The clocks event reasons by name, whether a thermal slowdown (software or hardware) is
    among them, and whether any reason other than GpuIdle is (`throttled`: the clocks are held
    below what the workload would run at, for a thermal, power or other cause); null when the
    reasons were not read."""
    if reasons is None:
        return dict.fromkeys(("clocks_event_reasons", "thermal_slowdown", "throttled"))
    return {
        "clocks_event_reasons": [
            name for bit, name in CLOCKS_EVENT_REASONS.items() if reasons & bit
        ],
        "thermal_slowdown": bool(reasons & THERMAL_SLOWDOWN),
        "throttled": bool(reasons & ~GPU_IDLE),
    }


def thermal(cuda_index: int = 0, module: Callable[[], Any] = load) -> Record:
    """The GPU's thermal state now: its temperature (°C, `temperature`), its SM clock (MHz), the
    current clocks event reasons with `thermal_slowdown` and `throttled` (`reason_fields`), each
    read on its own (`read_fields`); null figures with the reason where NVML cannot be read."""
    try:
        with session(module) as nvml:
            device = handle(nvml, cuda_index)
            found = read_fields(nvml, {
                "temperature_celsius": lambda: temperature(nvml, device),
                "sm_clock_mhz": lambda: int(nvml.nvmlDeviceGetClockInfo(device,
                                                                        nvml.NVML_CLOCK_SM)),
                "reasons": lambda: event_reasons(nvml, device),
            })  # fmt: skip
            reasons = found.pop("reasons")
            if "reasons" in found["unread"]:
                found["unread"]["clocks_event_reasons"] = found["unread"].pop("reasons")
            return {**found, **reason_fields(reasons), "reason": None}
    except NvmlUnavailable as error:
        return unavailable(THERMAL_FIELDS, error)


MEMORY_FIELDS = ("total_bytes", "free_bytes", "used_bytes")


def memory(cuda_index: int = 0, module: Callable[[], Any] = load) -> Record:
    """The GPU's total, free and used memory now (bytes; `nvmlDeviceGetMemoryInfo`, "Retrieves the
    amount of used, free, reserved and total memory available on the device, in bytes"), or null
    figures with the reason. The free memory is nvmlMemory_t's `free`, "Unallocated device memory
    (in bytes)"; `used` is the "Sum of Reserved and Allocated device memory (in bytes)" (NVML API
    Reference). `runtime.memory.free_memory` is the one place that reads it for a record."""
    fields = MEMORY_FIELDS
    try:
        with session(module) as nvml:
            info = nvml.nvmlDeviceGetMemoryInfo(handle(nvml, cuda_index))
            return {"total_bytes": int(info.total), "free_bytes": int(info.free),
                    "used_bytes": int(info.used), "unread": {}, "reason": None}  # fmt: skip
    except NvmlUnavailable as error:
        return unavailable(fields, error)


def utilization(cuda_index: int = 0, module: Callable[[], Any] = load) -> Record:
    """The GPU's utilization now (`nvmlDeviceGetUtilizationRates().gpu`, percent of the last
    sample period in which a kernel ran) and, read apart, the number of compute processes on it
    (`nvmlDeviceGetComputeRunningProcesses`), recorded only: in a container the process list is
    not reliable (NVML's reference says nothing of PID namespaces), so a failure to read it
    keeps the utilization (`read_fields`)."""
    try:
        with session(module) as nvml:
            device = handle(nvml, cuda_index)
            return {**read_fields(nvml, {
                "gpu_percent": lambda: int(nvml.nvmlDeviceGetUtilizationRates(device).gpu),
                "compute_processes": lambda: len(
                    nvml.nvmlDeviceGetComputeRunningProcesses(device)),
            }), "reason": None}  # fmt: skip
    except NvmlUnavailable as error:
        return unavailable(("gpu_percent", "compute_processes"), error)
