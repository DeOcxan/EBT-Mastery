"""The CUDA suite (marker `cuda`; method.md section 26.12), the counterpart of the MPS suite: run on
the GPU before any timing there (docs/reproducing.md, "Running v1.1 on an NVIDIA GPU (RunPod)"),
skipped where CUDA is unavailable. The W1 checks (`tests/test_w1.py`) and the key-value cache
(`tests/test_kv_cache.py`) have CUDA variants of their own under the same marker. Every test here
runs on the device configured by `select_device` (the fixture `configured_cuda` of conftest.py).

- the settings of PyTorch's reproducibility notes and of strict float32 are applied and recorded
  in the stamp, with the GPU, the driver, CUDA, cuDNN and the power limit;
- deterministic mode raises on an operation without a deterministic implementation;
- no TF32: a float32 product agrees with float64 within float32 rounding, far below TF32's error;
- NVML is read for real (stamp, thermal state, memory), and so is the GPU's energy counter;
- a Stage 1 invocation records the GPU identity of every record, read in a child process;
- one short training run of each family, repeated, gives bitwise the same parameters;
- one M1 setting runs in its own process on CUDA and records its configuration and NVML's thermal
  state.
"""

import json
import subprocess
import sys
import time

import pytest
import torch

from equipoise.runtime import nvml
from equipoise.runtime.device import (
    configured,
    cuda_settings,
    device_settings,
    gpu_identity,
    select_device,
)
from support import EXPECTED_SETTINGS, unconfigure
from tools import energy
from tools.v11_budget import machine
from tools.v11_budget.step import Training, parse

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend not available"),
]


def test_the_device_settings_are_applied_and_recorded():
    """Every setting first set to what `configure_cuda` must change (`test_runtime.unconfigure`:
    nondeterministic algorithms, benchmark on, cuDNN not deterministic, TF32 allowed in each of
    the five `fp32_precision` settings), then configured: each reads back as configured, and the
    stamp says so, with the GPU's UUID, SM count, compute capability and torch's architecture
    list naming this GPU's."""
    unconfigure()
    assert not configured(cuda_settings())
    device = select_device("cuda")
    stamp = device_settings(device)
    assert configured(cuda_settings()) and stamp["configured"], stamp["settings"]
    assert stamp["settings"] == EXPECTED_SETTINGS
    assert stamp["gpu_name"] and stamp["cuda"] and stamp["cudnn"]
    assert stamp["gpu_uuid"] and stamp["sm_count"] > 0
    assert stamp["kernel_architecture"] in stamp["arch_list"]
    assert stamp["nvml"]["reason"] is None and stamp["nvml"]["unread"] == {}, stamp["nvml"]
    assert stamp["nvml"]["driver"] and stamp["nvml"]["power_limit_watts"] > 0
    assert stamp["nvml"]["uuid"]


def test_the_invocation_records_the_identity_every_record_carries():
    """A Stage 1 invocation's GPU, read in a child process (`machine.invocation_gpu`), is the
    identity of this process's settings record (`runtime.device.gpu_identity`: no UUID, no
    driver), every field read."""
    found = machine.invocation_platform("cuda")["gpu"]
    assert found == gpu_identity(device_settings(select_device("cuda")))
    assert None not in found.values() and "uuid" not in found and "driver" not in found


def test_deterministic_mode_raises_on_a_nondeterministic_operation():
    """`torch.histc` on a CUDA tensor is listed by `use_deterministic_algorithms` (torch 2.15)
    among the operations that "will throw a RuntimeError when mode=True"."""
    with pytest.raises(RuntimeError, match="deterministic"):
        torch.histc(torch.rand(100, device="cuda"), bins=10)


def test_float32_products_are_not_computed_in_tf32():
    """TF32 keeps 10 mantissa bits (relative error about 1e-3 on a product of this size);
    strict float32 agrees with float64 within float32 rounding."""
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(1024, 1024, generator=generator, dtype=torch.float64)
    b = torch.randn(1024, 1024, generator=generator, dtype=torch.float64)
    exact = a @ b
    found = (a.float().cuda() @ b.float().cuda()).double().cpu()
    relative = ((found - exact).norm() / exact.norm()).item()
    assert relative < 1e-5, relative


def test_nvml_and_the_energy_counter_are_read_for_real():
    """Every field NVML is asked for is read on this GPU (`unread` empty: the temperature through
    `nvmlDeviceGetTemperatureV`, the clock reasons with `throttled`, the UUID, the utilization
    and, apart, the compute processes), and the energy counter grows under load."""
    reading = nvml.thermal(0)
    assert reading["reason"] is None and reading["unread"] == {}, reading
    assert 0 < reading["temperature_celsius"] < 120 and reading["sm_clock_mhz"] > 0
    assert isinstance(reading["thermal_slowdown"], bool) and isinstance(reading["throttled"], bool)
    assert nvml.memory(0)["total_bytes"] > 0
    assert nvml.stamp(0)["unread"] == {} and nvml.stamp(0)["uuid"]
    busy = nvml.utilization(0)
    assert busy["reason"] is None and busy["gpu_percent"] is not None, busy
    gpu = energy.GpuEnergy(0)
    assert gpu.reason is None, gpu.reason
    start = gpu.begin()
    x = torch.randn(4096, 4096, device="cuda")
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        x = (x @ x).tanh()
    torch.cuda.synchronize()
    record = gpu.end(start)
    assert record["reason"] is None and record["gpu_mj"] > 0


def test_the_energy_counter_is_checked_against_polled_power_for_real():
    """`tools.energy.CounterCheck` on this GPU under 8 s of load: the counter's update period
    is found from the fast polls, and its difference is compared with the integrated power (the
    energy check's `counter_consistent` is a measurement, judged there, not here)."""
    import threading
    from functools import partial

    check = energy.CounterCheck(partial(energy.nvml_reader, 0))
    poller = threading.Thread(target=check.run)
    poller.start()
    x = torch.randn(4096, 4096, device="cuda")
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        x = (x @ x).tanh()
    torch.cuda.synchronize()
    check.stop()
    poller.join()
    found = check.result()
    assert found["reason"] is None, found
    assert found["update_period_seconds"] is not None and found["update_period_seconds"] > 0
    assert found["ratio"] is not None and found["integrated_power_mj"] > 0


def trained_parameters(model: str, steps: int) -> list[torch.Tensor]:
    """The parameters after `steps` training steps of M1's workload (`step.Training`, random
    tokens from a seeded generator), from a fresh build."""
    args = parse(["--dim", "64", "--depth", "2", "--seq", "32", "--batch", "4", "--model", model,
                  "--steps", "2" if model == "ebt" else "0", "--device", "cuda",
                  "--head-width", "16"])  # fmt: skip
    training = Training(args)
    for _ in range(steps):
        training.step()
    return [p.detach().cpu().clone() for p in training.objective.module.parameters()]


@pytest.mark.parametrize("model", ["autoregressive", "ebt"])
def test_one_short_training_run_repeats_bitwise(model):
    first, second = trained_parameters(model, 3), trained_parameters(model, 3)
    assert len(first) == len(second)
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)


def test_an_m1_setting_runs_on_cuda_in_its_own_process_and_records_its_configuration(tmp_path):
    env = machine.child_environment("cuda", "1.0", "0.8")
    command = [sys.executable, "-m", "tools.v11_budget.step", "--dim", "64", "--depth", "2",
               "--seq", "32", "--batch", "4", "--model", "ebt", "--steps", "2", "--device",
               "cuda", "--head-width", "16", "--repeats", "2", "--steady-limit", "12"]  # fmt: skip
    done = subprocess.run(command, capture_output=True, text=True, env=env, check=True,
                          stdin=subprocess.DEVNULL)  # fmt: skip
    record = json.loads(done.stdout.strip().splitlines()[-1])
    conditions = record["conditions"]
    assert conditions["device"] == "cuda" and conditions["device_settings"]["configured"]
    assert set(conditions["gpu_thermal"]) == {"start", "end"}
    assert "thermal_pressure" not in conditions
    assert record["largest_memory_bytes"] > 0 and record["finite"]


REPEAT = """
import hashlib, sys
import torch
from tools.v11_budget.step import Training, parse
args = parse(["--dim", "384", "--depth", "6", "--seq", "64", "--batch", "4", "--model", sys.argv[1],
              "--steps", "2" if sys.argv[1] == "ebt" else "0", "--device", "cuda"])
training = Training(args)
for _ in range(3):
    training.step()
digest = hashlib.sha256()
for parameter in training.objective.module.parameters():
    digest.update(parameter.detach().cpu().numpy().tobytes())
print(digest.hexdigest())
"""
"""Three training steps of M1's workload at 384 × 6 in a fresh process, printing the SHA-256 of
the parameters' bytes."""


@pytest.mark.parametrize("model", ["autoregressive", "ebt"])
def test_a_short_training_run_at_384x6_repeats_bitwise_in_two_processes(model):
    """Two processes, each configured from the start by `select_device` (`Training`), give
    bitwise the same parameters (PyTorch's reproducibility notes: deterministic algorithms, the
    same software and hardware)."""
    env = machine.child_environment("cuda", "1.0", "0.8")
    digests = [
        subprocess.run([sys.executable, "-c", REPEAT, model], capture_output=True, text=True,
                       env=env, check=True, stdin=subprocess.DEVNULL).stdout.strip()
        for _ in range(2)
    ]  # fmt: skip
    assert digests[0] == digests[1] and len(digests[0]) == 64


@pytest.mark.parametrize("layout", ["full", "split"])
def test_the_thinking_steps_second_order_gradients_match_float64_on_the_cpu(layout):
    """The S2 double backward on CUDA in strict float32 against float64 on the CPU, within the
    float32 tolerance of the MPS check (docs/numerics.md, "Text EBT gradients")."""
    from test_mps import text_energy_gradients

    reference = text_energy_gradients("cpu", layout, torch.float64)
    computed = text_energy_gradients("cuda", layout)
    for expected, found in zip(reference, computed, strict=True):
        torch.testing.assert_close(found, expected, rtol=1.3e-6, atol=7.2e-05)
