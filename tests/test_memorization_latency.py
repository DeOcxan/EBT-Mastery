"""Memorization against the training text, and latency and memory snapshots (method.md sections 26.8
and 26.9)."""

import subprocess

import numpy as np
import pytest
import torch

from equipoise.config import TextTransformerConfig
from equipoise.inference.sampling import AutoregressiveSampler
from equipoise.metrics import latency as latency_module
from equipoise.metrics.latency import (
    repeats_for_percentile,
    throughput,
    time_own_score,
    time_to_first_character,
)
from equipoise.metrics.memorization import build_index, memorization, windows_of
from equipoise.models.text_transformer import CausalTransformer
from equipoise.runtime.device import host_cpu
from equipoise.runtime.memory import memory_snapshot
from support import CPU

TRAIN = np.random.default_rng(0).integers(0, 27, 400).astype(np.uint8)


def test_a_copied_span_counts_each_of_its_overlapping_windows():
    """A sample of 30 characters whose first 25 are training characters 100 to 124: its 11
    windows of 20 start at 0 to 10, and those starting at 0 to 5 lie inside the copy."""
    index = build_index(TRAIN)
    sample = np.concatenate((TRAIN[100:125], np.full(5, 26, dtype=np.uint8)))[None]
    held_out = np.full((1, 30), 26, dtype=np.uint8)
    result = memorization(torch.from_numpy(sample), torch.from_numpy(held_out), index)
    assert (result.sample_windows, result.sample_found) == (11, 6)
    assert result.sample_share == 6 / 11
    assert (result.reference_found, result.reference_share) == (0, 0.0)


def test_two_overlapping_copies_and_a_window_too_short():
    index = build_index(TRAIN)
    sample = np.concatenate((TRAIN[0:22], TRAIN[10:31]))[None]
    found = index.contains(windows_of(torch.from_numpy(sample), 20))
    # Windows starting at 0, 1, 2 (inside 0:22) and at 22, 23 (inside 10:31) are copies.
    assert np.nonzero(found)[0].tolist() == [0, 1, 2, 22, 23]
    empty = memorization(torch.zeros(1, 10), torch.zeros(1, 10), index)
    assert empty.sample_share is None and empty.sample_windows == 0


def test_a_forced_hash_collision_never_counts_as_a_copy():
    """Every window hashes to 0: each lookup meets every stored window and must compare
    characters."""
    index = build_index(TRAIN, hasher=lambda windows: np.zeros(len(windows), dtype=np.uint64))
    copied, other = TRAIN[50:70], np.full(20, 26, dtype=np.uint8)
    assert index.contains(np.stack((copied, other))).tolist() == [True, False]
    assert len(index.hashes) == len(TRAIN) - 19
    assert index.nbytes == TRAIN.nbytes + index.hashes.nbytes + index.starts.nbytes


def test_the_repeats_for_a_percentile_match_the_mlperf_count():
    """The 90th percentile within 0.5% at 99% confidence: 23 886 queries (MLPerf inference
    rules, section 3)."""
    assert repeats_for_percentile(0.9, 0.005, 0.99) == 23_886
    with pytest.raises(ValueError):
        repeats_for_percentile(1.0, 0.005, 0.99)


def small_sampler(device=CPU) -> AutoregressiveSampler:
    torch.manual_seed(0)
    model = CausalTransformer(TextTransformerConfig(9, 16, 1, "split", head_width=8)).to(device)
    return AutoregressiveSampler(model.eval(), context=32)


def test_latency_records_its_conditions_and_its_percentiles():
    sampler, prompt = small_sampler(), torch.tensor([1, 2, 3])
    first = time_to_first_character(
        sampler, prompt, 2, 1, temperature=1.0, warmup=1, repeats=5, seed=0, device=CPU,
        precision="float32",
    )  # fmt: skip
    assert first.measure == "time_to_first_character" and first.characters == 1
    assert len(first.seconds) == first.repeats == 5
    assert first.median_seconds <= first.p90_seconds <= max(first.seconds)
    rate = throughput(
        sampler, prompt, 2, 8, 1, temperature=0.7, warmup=0, repeats=3, seed=0, device=CPU,
        precision="float32",
    )  # fmt: skip
    assert rate.median_characters_per_second == pytest.approx(16 / rate.median_seconds)
    conditions = rate.conditions
    assert (conditions.device, conditions.batch_size, conditions.sequence_length) == ("cpu", 2, 11)
    assert (first.conditions.temperature, conditions.temperature) == (1.0, 0.7)
    assert conditions.torch == torch.__version__ and len(conditions.load_average) == 3
    memory = memory_snapshot(CPU)
    assert memory.tensor_allocated_bytes is None and memory.process_max_rss_bytes > 0
    assert "process" in memory.source
    # Every timing carries its device's configuration; on the CPU no peak to reset and no GPU
    # thermal reading (owner, 2026-12-03).
    assert conditions.device_settings == {"type": "cpu", "host_cpu": host_cpu()}
    assert rate.peak_memory_reset is False and rate.thermal is None


def test_the_free_memory_is_the_one_nvml_definition_on_cuda_and_null_on_the_cpu(monkeypatch):
    """v1.1's free memory (owner, 2026-12-31) is `runtime.memory.free_memory`: NVML's free
    device memory on CUDA, null with the reason on the CPU, on every system; no macOS tool is run.
    Before, the conditions read macOS's `memory_pressure`, and null "outside macOS"."""
    from equipoise.runtime import memory

    def refused(*args, **kwargs):
        raise AssertionError("a tool was run to read the free memory")

    monkeypatch.setattr(subprocess, "run", refused)
    found = latency_module.conditions(CPU, 1, 1, "float32", None)
    assert found.free_memory_bytes is None
    assert found.free_memory_reason == "read on CUDA only, not on cpu"
    reading = {"total_bytes": 24, "free_bytes": 20, "used_bytes": 4, "unread": {}, "reason": None}
    monkeypatch.setattr(memory.nvml, "memory", lambda index: {**reading, "index": index})
    assert memory.free_memory("cuda:2") == {**reading, "index": 2}
    assert memory.free_memory(torch.device("cuda"))["index"] == 0
    assert latency_module.free_memory is memory.free_memory


def test_v1_1_times_and_measures_memory_on_the_cpu_and_cuda_only():
    """A device whose queue nothing waits for would give a wrong time silently: v1.1's timing
    refuses MPS (owner, 2026-12-31); before, it synchronized MPS."""
    with pytest.raises(ValueError, match="CPU and CUDA only"):
        latency_module.synchronize(torch.device("mps"))
    with pytest.raises(ValueError, match="CPU and CUDA only"):
        memory_snapshot(torch.device("mps"))


class CountingSampler(AutoregressiveSampler):
    """Counts the calls of generation and of the own score."""

    calls: dict

    def draw(self, *args):
        self.calls["generate"] += 1
        self.calls.setdefault("temperatures", set()).add(args[3])
        return super().draw(*args)

    def own_score(self, *args):
        self.calls["own_score"] += 1
        return super().own_score(*args)


def test_c6_times_generation_only_and_the_own_score_apart():
    torch.manual_seed(0)
    model = CausalTransformer(TextTransformerConfig(9, 16, 1, "split", head_width=8)).eval()
    sampler = CountingSampler(model, context=32)
    sampler.calls = {"generate": 0, "own_score": 0}
    prompt = torch.tensor([1, 2, 3])
    options = {"warmup": 1, "repeats": 3, "seed": 0, "device": CPU, "precision": "float32"}
    throughput(sampler, prompt, 2, 4, 1, temperature=0.6, **options)
    assert sampler.calls == {"generate": 4, "own_score": 0, "temperatures": {0.6}}
    generated = sampler.generate(prompt, 2, 4, 1.0, 1, torch.Generator().manual_seed(0))
    scored = time_own_score(sampler, prompt, generated, 1, **options)
    assert scored.measure == "own_score" and sampler.calls["own_score"] == 4
    assert scored.conditions.temperature is None
    assert scored.largest_memory.process_max_rss_bytes > 0


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend not available")
def test_a_cuda_timing_resets_the_peak_and_reads_the_gpu_thermal_state():
    device = torch.device("cuda")
    sampler = small_sampler(device)
    result = time_to_first_character(
        sampler, torch.tensor([1, 2]), 2, 1, temperature=1.0, warmup=1, repeats=3, seed=0,
        device=device, precision="float32",
    )  # fmt: skip
    assert result.peak_memory_reset and set(result.thermal) == {"start", "end"}
    assert result.conditions.device_settings["configured"]
    assert result.largest_memory.driver_allocated_bytes > 0


def fake_cuda_memory(monkeypatch, calls: list) -> None:
    """The CUDA memory functions as fakes recording the order of calls: the reserved peak is what
    the caching allocator held since the last reset (1000 before any reset)."""
    peak = {"reserved": 1000}

    def empty_cache():
        calls.append("empty_cache")

    def reset(device=None):
        calls.append("reset_peak_memory_stats")
        peak["reserved"] = 10

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: 5)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device=None: peak["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 1000)


def test_a_cuda_timing_starts_with_an_empty_cache_and_a_reset_peak(monkeypatch):
    """On CUDA every timing begins, before its warm-up calls, with `torch.cuda.empty_cache` then
    `reset_peak_memory_stats`, and its snapshot is the reserved peak since then
    (`max_memory_reserved`), not the reservation the process holds now (`memory_reserved`, 1000
    here); before, the reset came after the warm-up, the cache was never emptied and the
    snapshot read the current reservation."""
    calls = []
    fake_cuda_memory(monkeypatch, calls)
    seconds, largest = latency_module.timed_calls(
        lambda: calls.append("call"), 2, 3, torch.device("cuda")
    )
    assert calls == ["empty_cache", "reset_peak_memory_stats"] + ["call"] * 5
    assert len(seconds) == 3
    assert (largest.tensor_allocated_bytes, largest.driver_allocated_bytes) == (5, 10)


def test_a_training_run_starts_its_own_cuda_peak_before_anything_is_built(monkeypatch):
    """`build_run` begins with `runtime.memory.start_peak` on its device, before the model is
    seeded or built, so that a run after another in the same process logs its own peak; before,
    nothing reset the peak between runs."""
    from equipoise.experiments import text8_setup

    calls = []

    class Started(Exception):
        pass

    def start_peak(device):
        calls.append(("start_peak", device.type))
        raise Started

    monkeypatch.setattr(text8_setup, "start_peak", start_peak)
    monkeypatch.setattr(text8_setup, "seed_everything", lambda seed: calls.append("seed"))
    with pytest.raises(Started):
        text8_setup.build_run(None, None, None, "", "", "", torch.device("cuda"), None, None)
    assert calls == [("start_peak", "cuda")]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend not available")
def test_on_cuda_a_small_timing_after_a_large_one_records_its_own_smaller_peak():
    """A large batch then a small batch timed in one process: the second's reserved and
    allocated peaks are its own, smaller than the first's (the cache emptied and the peak reset
    at the start of each timing)."""
    from equipoise.runtime.device import select_device

    device = select_device("cuda")
    sampler = small_sampler(device)
    options = dict(temperature=1.0, warmup=1, repeats=2, seed=0, device=device,
                   precision="float32")  # fmt: skip
    large = throughput(sampler, torch.tensor([1, 2]), 4096, 16, 1, **options)
    small = throughput(sampler, torch.tensor([1, 2]), 1, 16, 1, **options)
    assert small.largest_memory.driver_allocated_bytes < large.largest_memory.driver_allocated_bytes
    assert small.largest_memory.tensor_allocated_bytes < large.largest_memory.tensor_allocated_bytes
