"""Memory of the device a run uses, for the peak memory of the training log (method.md section
23.5) and the conditions of the latency measurements (`metrics/latency.py`, method.md section
26.9). Here, apart from the latency timing, so that the training code does not include it."""

import resource
import sys
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MemorySnapshot:
    """What the device reports at one moment. On MPS the memory allocated to tensors and to the
    Metal driver now (torch has no MPS peak counter). On CUDA the peaks since the last
    `start_peak`, which every timing and every training run calls first: the memory occupied by
    tensors (`torch.cuda.max_memory_allocated`, "the maximum GPU memory occupied by tensors in
    bytes") and the memory the caching allocator held (`torch.cuda.max_memory_reserved`, "the
    maximum GPU memory managed by the caching allocator in bytes"), each of which "By default
    ... returns the peak ... since the beginning of this program" unless
    `torch.cuda.reset_peak_memory_stats` resets "the starting point in tracking this metric"
    (their docstrings, torch 2.15); the reserved peak bounds what the device had to provide. On
    the CPU only the process's peak resident set size, which is process memory, not tensor
    memory (tracemalloc does not see PyTorch's tensor allocations)."""

    device: str
    tensor_allocated_bytes: int | None
    driver_allocated_bytes: int | None
    """MPS: the Metal driver's allocation now; CUDA: the caching allocator's reserved peak."""
    process_max_rss_bytes: int
    source: str


def start_peak(device: torch.device) -> None:
    """Begin a timing or a training run on CUDA: release the cached memory that no tensor
    occupies (`torch.cuda.empty_cache`, which "Release[s] all unoccupied cached memory currently
    held by the caching allocator", torch 2.15), so that memory a previous run of the process
    reserved is not counted, then reset the peak statistics
    (`torch.cuda.reset_peak_memory_stats`), so that the next snapshot's peaks are this run's
    own. Nothing on the CPU and MPS, which keep no peak."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def memory_snapshot(device: torch.device) -> MemorySnapshot:
    # ru_maxrss is in bytes on macOS and in kibibytes on Linux.
    scale = 1 if sys.platform == "darwin" else 1024
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    if device.type == "mps":
        return MemorySnapshot(
            str(device),
            torch.mps.current_allocated_memory(),
            torch.mps.driver_allocated_memory(),
            rss,
            "MPS current and driver allocations; process peak resident set size",
        )
    if device.type == "cuda":
        return MemorySnapshot(
            str(device),
            torch.cuda.max_memory_allocated(device),
            torch.cuda.max_memory_reserved(device),
            rss,
            "CUDA peak tensor allocation and peak caching-allocator reservation since the run's "
            "start; process peak resident set size",
        )
    return MemorySnapshot(
        str(device), None, None, rss, "process peak resident set size (process memory)"
    )


def memory_size(snapshot: MemorySnapshot) -> int:
    """The driver allocation on MPS, the caching allocator's reserved peak since the run's
    `start_peak` on CUDA, the process's peak resident set size elsewhere."""
    if snapshot.driver_allocated_bytes is not None:
        return snapshot.driver_allocated_bytes
    return snapshot.process_max_rss_bytes
