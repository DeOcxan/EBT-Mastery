"""Latency, throughput and memory (method.md section 26.9; design.md section 5, Latency and Peak
memory).

C6 times generation alone, without the own score, for every family: time to first character and
throughput are timed through `Sampler.generate` of `inference/sampling.py` at a batch size and a
knob value; the own score is timed apart (`time_own_score`) and reported as a C3 cost. Each:
`warmup` calls first, then `repeats` timed calls, each read from `time.perf_counter` with the device
synchronized before every clock read (on MPS `torch.mps.synchronize`, on CUDA
`torch.cuda.synchronize`). The median and the 90th
percentile of the timed calls are reported (NumPy's default percentile, linear between order
statistics). `repeats_for_percentile` gives the calls needed for a percentile's error to stay within
a margin at a confidence, by the normal approximation n = ⌈z² p (1 - p) / margin²⌉ (23 886 calls for
the 90th percentile at 0.5% and 99%, the count C6 uses; the table of the MLPerf inference rules
rounds it up to 24 576 and calls itself a suggested starting point). Every result carries the
conditions of design.md section 5 in one record.
"""

import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import torch
from torch import Tensor

from equipoise.inference.sampling import Generated, Sampler
from equipoise.runtime import make_generator, nvml
from equipoise.runtime.device import device_settings
from equipoise.runtime.memory import MemorySnapshot, memory_size, memory_snapshot, start_peak


def repeats_for_percentile(percentile: float, margin: float, confidence: float) -> int:
    """The timed calls for the `percentile` (for example 0.9) to have an error at most `margin`
    (for example 0.005) at `confidence` (for example 0.99): ceil(z² p (1 - p) / margin²)."""
    if not (0 < percentile < 1 and margin > 0 and 0 < confidence < 1):
        raise ValueError("0 < percentile < 1, margin > 0 and 0 < confidence < 1")
    z = statistics.NormalDist().inv_cdf((1 + confidence) / 2)
    return math.ceil(z * z * percentile * (1 - percentile) / margin**2)


def free_memory() -> tuple[int | None, str | None]:
    """Free memory from macOS's `memory_pressure` (its free percentage of `hw.memsize`), with
    null and the reason where it is not read: outside macOS (on CUDA the device's memory is in
    the latency record's `largest_memory`), or when the tools fail or print another form."""
    if sys.platform != "darwin":
        return None, f"not read outside macOS ({sys.platform})"
    try:
        pressure = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
        total = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
    except FileNotFoundError as error:
        return None, f"memory_pressure or sysctl not run: {error}"
    found = re.search(r"free percentage: (\d+)%", pressure)
    if found is None or not total.stdout.strip().isdigit():
        return None, "memory_pressure or sysctl printed another form"
    return int(found.group(1)) * int(total.stdout) // 100, None


@dataclass(frozen=True)
class Conditions:
    """The conditions of a latency or memory measurement (design.md section 5)."""

    machine: str
    processor: str
    device: str
    batch_size: int
    sequence_length: int
    precision: str
    temperature: float | None
    """The sampling temperature of the timed generation; None for the own score, which draws
    nothing."""
    python: str
    torch: str
    numpy: str
    free_memory_bytes: int | None
    free_memory_reason: str | None
    """Why the free memory is null (`free_memory`); null when it was read."""
    load_average: tuple[float, float, float]
    """The 1, 5 and 15-minute load averages: the trace of other running processes, which cannot
    be listed from inside the measurement."""
    device_settings: dict
    """The device's configuration (`runtime.device.device_settings`): on CUDA the deterministic
    and strict-float32 settings, the GPU, the driver, CUDA, cuDNN and the power limit."""


def conditions(
    device: torch.device,
    batch_size: int,
    sequence_length: int,
    precision: str,
    temperature: float | None,
) -> Conditions:
    """The conditions now."""
    return Conditions(
        platform.platform(),
        platform.machine(),
        str(device),
        batch_size,
        sequence_length,
        precision,
        temperature,
        platform.python_version(),
        torch.__version__,
        np.__version__,
        *free_memory(),
        tuple(float(x) for x in os.getloadavg()),
        device_settings(device),
    )


def gpu_thermal(device: torch.device) -> dict | None:
    """NVML's thermal reading of a CUDA device now (`runtime.nvml.thermal`); None elsewhere."""
    if device.type != "cuda":
        return None
    return nvml.thermal(device.index if device.index is not None else torch.cuda.current_device())


def ended(device: torch.device, begun: dict | None) -> dict | None:
    """A timing's thermal readings on CUDA, at its start (`begun`) and now; None elsewhere."""
    return None if begun is None else {"start": begun, "end": gpu_thermal(device)}


TIMED_PERCENTILE = 90
"""The tail percentile reported with the median (C6, design.md section 4.5)."""


def synchronize(device: torch.device) -> None:
    """Wait for the device's queued work (MPS, CUDA); nothing on the CPU."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


class Measure(StrEnum):
    TIME_TO_FIRST_CHARACTER = "time_to_first_character"
    THROUGHPUT = "throughput"
    OWN_SCORE = "own_score"
    """The own score of generated characters, a C3 cost, timed apart from generation."""


@dataclass(frozen=True)
class Latency:
    conditions: Conditions
    measure: Measure
    knob: int
    characters: int
    """Characters generated per row in each call."""
    warmup: int
    repeats: int
    seconds: tuple[float, ...]
    median_seconds: float
    p90_seconds: float
    median_characters_per_second: float
    """batch size · characters / median seconds."""
    largest_memory: MemorySnapshot
    """The snapshot with the most driver (MPS), reserved (CUDA: the peak since the timing began,
    `runtime.memory.memory_snapshot`) or process memory, taken after every timed call."""
    peak_memory_reset: bool
    """On CUDA, the timing began with `runtime.memory.start_peak`, before its warm-up calls: the
    cached memory released (`torch.cuda.empty_cache`) and the peak statistics reset
    (`torch.cuda.reset_peak_memory_stats`), so that `largest_memory` is this timing's own:
    `torch.cuda.max_memory_allocated` and `max_memory_reserved` otherwise measure the peak "since
    the beginning of this program" (their docstrings, torch 2.15); the warm-up calls, the same
    workload, come after it, so that no timed call allocates the cache afresh. False on the CPU
    and MPS, which keep no peak."""
    thermal: dict | None
    """On CUDA, NVML's thermal reading of the GPU at the start and end of the timed calls
    (`runtime.nvml.thermal`: temperature, SM clock, clocks event reasons, thermal slowdown);
    None elsewhere."""


def timed_calls(
    call: Callable[[], object], warmup: int, repeats: int, device: torch.device
) -> tuple[list[float], MemorySnapshot]:
    """Seconds of `repeats` calls after `warmup` calls, the device synchronized before every
    clock read, and the largest memory snapshot taken after a timed call; on CUDA the timing
    begins with `start_peak` (`Latency.peak_memory_reset`)."""
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup ≥ 0 and repeats ≥ 1")
    start_peak(device)
    for _ in range(warmup):
        call()
    seconds, largest = [], None
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        call()
        synchronize(device)
        seconds.append(time.perf_counter() - start)
        snapshot = memory_snapshot(device)
        if largest is None or memory_size(snapshot) > memory_size(largest):
            largest = snapshot
    return seconds, largest


def latency_record(
    kind: Measure,
    seconds: list[float],
    largest: MemorySnapshot,
    batch: int,
    characters: int,
    knob: int,
    sequence_length: int,
    warmup: int,
    device: torch.device,
    precision: str,
    temperature: float | None,
    thermal: dict | None,
) -> Latency:
    median = float(np.median(seconds))
    return Latency(
        conditions(device, batch, sequence_length, precision, temperature),
        kind,
        knob,
        characters,
        warmup,
        len(seconds),
        tuple(seconds),
        median,
        float(np.percentile(seconds, TIMED_PERCENTILE)),
        batch * characters / median,
        largest,
        device.type == "cuda",
        thermal,
    )


def time_generation(
    kind: Measure,
    sampler: Sampler,
    prompt: Tensor,
    batch: int,
    characters: int,
    knob: int,
    *,
    temperature: float,
    warmup: int,
    repeats: int,
    seed: int,
    device: torch.device,
    precision: str,
) -> Latency:
    """C6: the time of `Sampler.generate` alone at `temperature`, without the own score, each
    call from a generator seeded with `seed`."""

    def call() -> None:
        sampler.generate(prompt, batch, characters, temperature, knob, make_generator(seed))

    begun = gpu_thermal(device)
    seconds, largest = timed_calls(call, warmup, repeats, device)
    return latency_record(
        kind, seconds, largest, batch, characters, knob, len(prompt) + characters, warmup,
        device, precision, temperature, ended(device, begun),
    )  # fmt: skip


def time_to_first_character(
    sampler: Sampler, prompt: Tensor, batch: int, knob: int, **options
) -> Latency:
    """The time of generating one character per row (`time_generation`)."""
    return time_generation(
        Measure.TIME_TO_FIRST_CHARACTER, sampler, prompt, batch, 1, knob, **options
    )


def throughput(
    sampler: Sampler, prompt: Tensor, batch: int, characters: int, knob: int, **options
) -> Latency:
    """The time of generating `characters` characters per row, and the characters per second
    (`time_generation`)."""
    return time_generation(Measure.THROUGHPUT, sampler, prompt, batch, characters, knob, **options)


def time_own_score(
    sampler: Sampler,
    prompt: Tensor,
    generated: Generated,
    knob: int,
    *,
    warmup: int,
    repeats: int,
    seed: int,
    device: torch.device,
    precision: str,
) -> Latency:
    """The time of the own score of generated sequences (`Sampler.own_score`), a C3 cost reported
    apart from the generation time of C6."""

    def call() -> None:
        sampler.own_score(prompt, generated, make_generator(seed))

    batch, characters = generated.sequences.shape
    begun = gpu_thermal(device)
    seconds, largest = timed_calls(call, warmup, repeats, device)
    return latency_record(
        Measure.OWN_SCORE, seconds, largest, batch, characters, knob, len(prompt) + characters,
        warmup, device, precision, None, ended(device, begun),
    )  # fmt: skip
