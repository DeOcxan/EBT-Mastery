"""Device selection without fallback, its configuration on CUDA, NVML's readings, and seeding
(docs/numerics.md; method.md section 26.12). The CUDA settings are checked here with CUDA
reported available, so that they run on any machine; `tests/test_cuda.py` checks them on a GPU."""

import ast
import json
import os
import platform
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from equipoise.runtime import device as device_module
from equipoise.runtime import make_generator, nvml, seed_everything, select_device
from equipoise.runtime.device import (
    CUDA_ENVIRONMENT,
    configure_cuda,
    configured,
    cuda_settings,
    device_settings,
    host_cpu,
)
from support import EXPECTED_SETTINGS, unconfigure


def test_cpu_is_selected():
    assert select_device("cpu") == torch.device("cpu")
    assert device_settings(torch.device("cpu")) == {"type": "cpu", "host_cpu": host_cpu()}


def test_every_device_record_holds_the_hosts_cpu_model_and_core_count(tmp_path, monkeypatch):
    """The host's CPU (owner, 2026-12-31: on small models the step time can depend on it) is
    recorded with every device, read from /proc/cpuinfo's "model name" where Linux has it (as
    lscpu(1) reads it, proc_cpuinfo(5)), and never compared: it is not in the platform identity.
    Before, no record held it."""
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\nvendor_id\t: AuthenticAMD\n"
        "model name\t: AMD EPYC 7282 16-Core Processor\n\n"
        "processor\t: 1\nmodel name\t: AMD EPYC 7282 16-Core Processor\n"
    )
    assert device_module.cpu_model(cpuinfo) == "AMD EPYC 7282 16-Core Processor"
    assert device_module.cpu_model(tmp_path / "absent") in (platform.processor(),
                                                            platform.machine())  # fmt: skip
    monkeypatch.setattr(device_module, "CPUINFO", cpuinfo)
    assert host_cpu() == {"model": "AMD EPYC 7282 16-Core Processor",
                          "logical_cpus": os.cpu_count()}  # fmt: skip
    settings = device_settings(torch.device("cpu"))
    assert settings["host_cpu"]["model"] == "AMD EPYC 7282 16-Core Processor"
    identity = device_module.platform_identity(settings, torch.__version__)
    assert "host_cpu" not in json.dumps(identity)


def test_unavailable_mps_raises_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="not available"):
        select_device("mps")


def test_unavailable_cuda_raises_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA backend is not available"):
        select_device("cuda")


def test_unknown_device_is_rejected():
    with pytest.raises(ValueError, match="device must be one of"):
        select_device("tpu")


@pytest.fixture
def restored():
    """The process's determinism and precision settings, restored after the test, so that
    configuring CUDA in a test leaves the other tests as they were."""
    saved = (torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)  # fmt: skip
    precisions = {name: device_module.precision_holder(*where).fp32_precision
                  for name, where in device_module.FP32_PRECISION_SETTINGS.items()}  # fmt: skip
    yield
    deterministic, warn_only, benchmark, cudnn_deterministic = saved
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = (
        benchmark, cudnn_deterministic,
    )  # fmt: skip
    for name, where in device_module.FP32_PRECISION_SETTINGS.items():
        device_module.precision_holder(*where).fp32_precision = precisions[name]


def test_configuring_cuda_applies_every_setting_before_any_work(monkeypatch, restored):
    """Every setting first set to another value (`unconfigure`), then configured: each reads back
    as configured through PyTorch 2.15's `fp32_precision` API alone, the environment variables
    included, so that deleting any line of `configure_cuda` fails here, on the CPU. Before, the
    settings were the legacy `allow_tf32` flags and `set_float32_matmul_precision`, mixed with
    nothing of the new API, and `cudnn.conv` and `cudnn.rnn` stayed "tf32"."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    unconfigure()
    assert not configured(cuda_settings(CUDA_ENVIRONMENT))
    environ = {}
    configure_cuda(environ)
    assert environ == {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TRITON_DEFAULT_FP_FUSION": "1"}
    found = cuda_settings(environ)
    assert found == EXPECTED_SETTINGS == device_module.CONFIGURED
    assert configured(found)
    for name in EXPECTED_SETTINGS:
        if name.endswith("fp32_precision"):
            assert not configured({**found, name: "tf32"}), name


def test_no_module_sets_or_reads_the_legacy_tf32_api():
    """PyTorch 2.15: "we do not support to use mix of old and new settings" (CUDA semantics,
    TF32 section). No code under src/, tools/ or tests/ uses `allow_tf32`,
    `set_float32_matmul_precision` or `get_float32_matmul_precision` (as an attribute or a
    name; text may mention them); before, `configure_cuda` set the first two and read them
    back."""
    root = Path(__file__).resolve().parents[1]
    legacy = {"allow_tf32", "set_float32_matmul_precision", "get_float32_matmul_precision"}
    found = [
        f"{path.relative_to(root)}:{node.lineno}"
        for folder in ("src", "tools", "tests")
        for path in sorted((root / folder).rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text()))
        if (isinstance(node, ast.Attribute) and node.attr in legacy)
        or (isinstance(node, ast.Name) and node.id in legacy)
    ]
    assert found == []


@pytest.mark.parametrize("variable", device_module.OVERRIDES)
@pytest.mark.parametrize("value", ["0", "1", ""])
def test_an_override_in_the_environment_is_refused_whatever_its_value(
    monkeypatch, restored, variable, value
):
    """TORCH_ALLOW_TF32_CUBLAS_OVERRIDE and NVIDIA_TF32_OVERRIDE override the settings from the
    environment (PyTorch 2.15, CUDA Environment Variables), and TRITON_FORCE_DISABLE_FP_FUSION
    Triton's fusion (Triton 3.9.0 release notes); set to any value, even empty,
    `configure_cuda` refuses before applying anything. Before, neither was looked at."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    environ = {variable: value}
    with pytest.raises(RuntimeError, match=variable):
        configure_cuda(environ)
    assert environ == {variable: value}


@pytest.mark.parametrize(("variable", "other"), [
    ("CUBLAS_WORKSPACE_CONFIG", ":16:8"), ("TRITON_DEFAULT_FP_FUSION", "0"),
])  # fmt: skip
def test_a_cuda_variable_set_otherwise_or_too_late_is_refused(
    monkeypatch, restored, variable, other
):
    """Before, TRITON_DEFAULT_FP_FUSION was neither set, nor recorded, nor looked at: Triton ran
    on its default, which Triton 3.10 changes."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    with pytest.raises(ValueError, match=f"{variable}='{other}'"):
        configure_cuda({variable: other})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match=f"initialized before {variable}"):
        configure_cuda({name: v for name, v in CUDA_ENVIRONMENT.items() if name != variable})
    configure_cuda(dict(CUDA_ENVIRONMENT))  # set before: accepted


def fake_gpu(monkeypatch, uuid="GPU-58c4", sm_count=128, capability=(8, 9),
             arch_list=("sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120")):  # fmt: skip
    """A CUDA device as torch would report it, on any machine."""
    properties = SimpleNamespace(uuid=uuid, multi_processor_count=sm_count,
                                 major=capability[0], minor=capability[1])  # fmt: skip
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA GeForce RTX 4090")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: properties)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: capability)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: list(arch_list))
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91200)
    monkeypatch.setattr(
        device_module.nvml,
        "stamp",
        lambda index: {"name": "x", "driver": "580.95.05", "reason": None},
    )


def test_the_cuda_stamp_records_settings_gpu_versions_environment_and_nvml(monkeypatch):
    """The GPU's UUID, SM count and compute capability (cuBLAS's reproducibility holds for "the
    same architecture and the same number of SMs"), torch's architecture list, the recorded
    environment variables (null when unset), `fill_uninitialized_memory` and the RunPod
    variables that are set; none of these was recorded before."""
    fake_gpu(monkeypatch)
    environ = {"CUDA_VISIBLE_DEVICES": "0", "PYTORCH_ALLOC_CONF": "expandable_segments:True",
               "RUNPOD_POD_ID": "abc123", "RUNPOD_GPU_COUNT": "1"}  # fmt: skip
    found = device_settings(torch.device("cuda"), environ)
    assert found["type"] == "cuda" and found["index"] == 0
    assert found["gpu_name"] == "NVIDIA GeForce RTX 4090" and found["cudnn"] == 91200
    assert (found["gpu_uuid"], found["sm_count"], found["compute_capability"]) == (
        "GPU-58c4",
        128,
        "8.9",
    )
    assert found["arch_list"] == ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
    assert found["kernel_architecture"] == "sm_86"
    assert set(found["settings"]) == set(EXPECTED_SETTINGS)
    assert found["environment"] == {
        "CUDA_LAUNCH_BLOCKING": None, "PYTORCH_CUDA_ALLOC_CONF": None,
        "PYTORCH_ALLOC_CONF": "expandable_segments:True", "CUDA_VISIBLE_DEVICES": "0",
        "CUDA_DEVICE_ORDER": None,
    }  # fmt: skip
    assert found["runpod"] == {"RUNPOD_POD_ID": "abc123", "RUNPOD_GPU_COUNT": "1"}
    assert found["fill_uninitialized_memory"] is torch.utils.deterministic.fill_uninitialized_memory
    assert found["nvml"]["driver"] == "580.95.05" and "configured" in found and "cuda" in found
    identity = device_module.gpu_identity(found)
    assert identity == {"name": "NVIDIA GeForce RTX 4090", "sm_count": 128,
                        "compute_capability": "8.9", "cuda": torch.version.cuda,
                        "cudnn": 91200}  # fmt: skip
    platform = device_module.platform_identity(found, torch.__version__)
    assert "runpod" not in json.dumps(platform) and "environment" not in platform


GPU = {"name": "NVIDIA GeForce RTX 4090", "sm_count": 128, "compute_capability": "8.9",
       "cuda": "13.2", "cudnn": 91200}  # fmt: skip


def test_two_hosts_of_the_same_gpu_have_one_identity():
    """Two settings records of RTX 4090s on two hosts, another UUID and driver: one GPU identity
    and no platform difference (owner, 2026-12-03; NVIDIA cuBLAS 13.2.2 section 2.1.4, bit-wise
    results "on GPUs with the same architecture and the same number of SMs"); the UUID and the
    driver stay in the settings record. Before, both were in the identity and differed."""
    settings = {"type": "cuda", "gpu_name": GPU["name"], "gpu_uuid": "GPU-1", "sm_count": 128,
                "compute_capability": "8.9", "cuda": "13.2", "cudnn": 91200,
                "nvml": {"uuid": "GPU-1", "driver": "580.95.05"}, "settings": {}}  # fmt: skip
    other = {**settings, "gpu_uuid": "GPU-2", "nvml": {"uuid": "GPU-2", "driver": "595.71.05"}}
    assert device_module.gpu_identity(settings) == device_module.gpu_identity(other) == GPU
    assert (
        device_module.platform_differences(
            device_module.platform_identity(settings, "2.15.0"),
            device_module.platform_identity(other, "2.15.0"),
        )
        == []
    )


@pytest.mark.parametrize(
    ("name", "other"),
    [("name", "NVIDIA GeForce RTX 5090"), ("sm_count", 114), ("compute_capability", "9.0"),
     ("cuda", "13.0"), ("cudnn", 91000)],
)  # fmt: skip
def test_a_gpu_identity_differing_in_a_compared_field_is_another_gpu(name, other):
    assert not device_module.same_gpu(GPU, {**GPU, name: other})
    recorded = {"torch": "2.15.0", "device_type": "cuda", "gpu": GPU, "settings": {}}
    current = {**recorded, "gpu": {**GPU, name: other}}
    assert device_module.platform_differences(recorded, current) == ["gpu"]


def test_a_gpu_identity_with_a_null_field_never_matches():
    """`same_gpu`: a null compared field (an SM count not read) is a mismatch, never
    null == null, and so is a field one identity lacks or has beyond the other (an identity
    recorded before the compared fields changed); two CPU or MPS identities (None) match."""
    assert device_module.same_gpu(GPU, dict(GPU))
    assert device_module.same_gpu(None, None)
    assert not device_module.same_gpu(None, GPU) and not device_module.same_gpu(GPU, None)
    unread = {**GPU, "sm_count": None}
    assert not device_module.same_gpu(unread, dict(unread))
    older = {**GPU, "uuid": "GPU-1", "driver": "580.95.05"}
    assert not device_module.same_gpu(older, GPU)
    recorded = {"torch": "2.15.0", "device_type": "cuda", "gpu": unread, "settings": {}}
    assert device_module.platform_differences(recorded, dict(recorded)) == ["gpu"]
    assert not device_module.same_gpu_texts(json.dumps(unread), json.dumps(unread))
    assert device_module.same_gpu_texts("null", "null")
    assert not device_module.same_gpu_texts(None, "null")


def test_a_gpu_torch_has_no_kernels_for_is_refused_and_the_code_it_runs_is_recorded(monkeypatch):
    """A device runs the highest sm_XY of its major revision at or below its minor (CUDA C++
    Programming Guide 13.2.2, section 6.1.2): the RTX 4090 (8.9) runs sm_86 of torch 2.15's
    release build, which has no sm_89; a 12.1 device runs sm_120; a 8.0 device has nothing in
    a build of sm_86 and sm_90 and is refused. Before, nothing checked the architecture."""
    release = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
    assert device_module.kernel_architecture((8, 9), release) == "sm_86"
    assert device_module.kernel_architecture((12, 1), release) == "sm_120"
    assert device_module.kernel_architecture((9, 0), ["sm_90a"]) == "sm_90a"
    assert device_module.kernel_architecture((8, 0), ["sm_86", "sm_90", "compute_80"]) is None
    fake_gpu(monkeypatch, capability=(8, 0), arch_list=("sm_86", "sm_90"))
    with pytest.raises(RuntimeError, match=r"compute capability 8\.0.*sm_86"):
        device_module.require_supported_architecture(0)
    fake_gpu(monkeypatch, arch_list=release)
    assert device_module.require_supported_architecture(0) == "sm_86"
    assert device_settings(torch.device("cuda"), {})["kernel_architecture"] == "sm_86"


# NVML, read through a fake nvidia-ml-py


class FakeNvml:
    """The parts of nvidia-ml-py that `nvml` calls; `fail` names a function that raises."""

    NVML_TEMPERATURE_GPU, NVML_CLOCK_SM = 0, 1

    class NVMLError(Exception):
        pass

    def __init__(self, count=1, fail=None, reasons=0x20 | 0x4, shutdown_fails=False):
        self.count, self.fail, self.reasons, self.calls = count, fail, reasons, []
        self.shutdown_fails = shutdown_fails

    def __getattr__(self, name):
        raise AttributeError(name)

    def _call(self, name, value):
        self.calls.append(name)
        if name == self.fail:
            raise self.NVMLError(f"{name}: Not Supported")
        return value

    def nvmlInit(self):
        return self._call("nvmlInit", None)

    def nvmlShutdown(self):
        self.calls.append("nvmlShutdown")
        if self.shutdown_fails:
            raise self.NVMLError("Uninitialized")

    def nvmlDeviceGetCount(self):
        return self.count

    def nvmlDeviceGetHandleByIndex(self, index):
        return self._call("nvmlDeviceGetHandleByIndex", ("index", index))

    def nvmlDeviceGetHandleByUUID(self, uuid):
        return self._call("nvmlDeviceGetHandleByUUID", ("uuid", uuid))

    def nvmlDeviceGetName(self, handle):
        return self._call("nvmlDeviceGetName", b"NVIDIA GeForce RTX 4090")

    def nvmlSystemGetDriverVersion(self):
        return self._call("nvmlSystemGetDriverVersion", "580.95.05")

    def nvmlDeviceGetEnforcedPowerLimit(self, handle):
        return self._call("nvmlDeviceGetEnforcedPowerLimit", 450_000)

    def nvmlDeviceGetMemoryInfo(self, handle):
        info = SimpleNamespace(total=24 * 2**30, free=23 * 2**30, used=2**30)
        return self._call("nvmlDeviceGetMemoryInfo", info)

    def nvmlDeviceGetUUID(self, handle):
        return self._call("nvmlDeviceGetUUID", "GPU-1a2b")

    def nvmlDeviceGetTemperatureV(self, handle, sensor):
        return self._call("nvmlDeviceGetTemperatureV", 71)

    def nvmlDeviceGetUtilizationRates(self, handle):
        return self._call("nvmlDeviceGetUtilizationRates", SimpleNamespace(gpu=4, memory=1))

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        return self._call("nvmlDeviceGetComputeRunningProcesses", [SimpleNamespace(pid=7)])

    def nvmlDeviceGetClockInfo(self, handle, kind):
        return self._call("nvmlDeviceGetClockInfo", 2520)

    def nvmlDeviceGetCurrentClocksEventReasons(self, handle):
        return self._call("nvmlDeviceGetCurrentClocksEventReasons", self.reasons)


def test_nvml_reads_the_stamp_the_thermal_state_and_the_memory():
    fake = FakeNvml()
    assert nvml.stamp(0, lambda: fake) == {
        "name": "NVIDIA GeForce RTX 4090", "uuid": "GPU-1a2b", "driver": "580.95.05",
        "power_limit_watts": 450.0, "memory_total_bytes": 24 * 2**30, "unread": {},
        "reason": None,
    }  # fmt: skip
    found = nvml.thermal(0, lambda: fake)
    assert found == {"temperature_celsius": 71, "sm_clock_mhz": 2520,
                     "clocks_event_reasons": ["sw_power_cap", "sw_thermal_slowdown"],
                     "thermal_slowdown": True, "throttled": True, "unread": {},
                     "reason": None}  # fmt: skip
    idle = nvml.thermal(0, lambda: FakeNvml(reasons=0x1))
    assert not idle["thermal_slowdown"] and not idle["throttled"]
    power = nvml.thermal(0, lambda: FakeNvml(reasons=0x1 | 0x4))
    assert power["throttled"] and not power["thermal_slowdown"]
    assert nvml.utilization(0, lambda: fake) == {
        "gpu_percent": 4,
        "compute_processes": 1,
        "unread": {},
        "reason": None,
    }
    assert nvml.thermal(0, lambda: FakeNvml(reasons=0x40))["thermal_slowdown"]
    found = nvml.thermal(0, lambda: FakeNvml(reasons=0x200 | 0x400))
    assert found["clocks_event_reasons"] == ["board_limit", "reliability"]
    assert not found["thermal_slowdown"]
    assert nvml.memory(0, lambda: fake)["free_bytes"] == 23 * 2**30
    assert fake.calls.count("nvmlInit") == fake.calls.count("nvmlShutdown") == 4
    assert "nvmlDeviceGetTemperatureV" in fake.calls


def test_an_nvml_reading_that_cannot_be_made_is_null_with_its_reason():
    """One field NVML does not support is null with its reason and the others are kept; before,
    one failed call made the whole reading null. A failed nvmlShutdown is NvmlUnavailable, a
    reading with its reason, never the raw NVMLError (which escaped before)."""
    found = nvml.thermal(0, lambda: FakeNvml(fail="nvmlDeviceGetTemperatureV"))
    assert found["temperature_celsius"] is None and found["reason"] is None
    assert "Not Supported" in found["unread"]["temperature_celsius"]
    assert found["sm_clock_mhz"] == 2520 and found["thermal_slowdown"] is True
    reasons = nvml.thermal(0, lambda: FakeNvml(fail="nvmlDeviceGetCurrentClocksEventReasons"))
    assert reasons["throttled"] is None and reasons["temperature_celsius"] == 71
    assert set(reasons["unread"]) == {"clocks_event_reasons"}
    stamp = nvml.stamp(0, lambda: FakeNvml(fail="nvmlDeviceGetEnforcedPowerLimit"))
    assert stamp["power_limit_watts"] is None and stamp["driver"] == "580.95.05"
    assert set(stamp["unread"]) == {"power_limit_watts"}
    processes = nvml.utilization(0, lambda: FakeNvml(fail="nvmlDeviceGetComputeRunningProcesses"))
    assert processes["gpu_percent"] == 4 and processes["compute_processes"] is None
    assert set(processes["unread"]) == {"compute_processes"}
    shut = nvml.thermal(0, lambda: FakeNvml(shutdown_fails=True))
    assert shut["temperature_celsius"] is None and "nvmlShutdown failed" in shut["reason"]
    stamp = nvml.stamp(0, lambda: FakeNvml(fail="nvmlInit"))
    assert stamp["driver"] is None and "nvmlInit failed" in stamp["reason"]

    def missing():
        raise nvml.NvmlUnavailable("nvidia-ml-py not installed (the extra `cuda`)")

    assert "not installed" in nvml.memory(0, missing)["reason"]


def test_nvml_names_the_gpu_cuda_names_or_refuses():
    assert nvml.nvml_index(0, 1, {}) == 0
    # More than one GPU in the machine: the PCI order is required even with one visible.
    with pytest.raises(nvml.NvmlUnavailable, match="2 GPUs in the machine"):
        nvml.nvml_index(0, 2, {"CUDA_VISIBLE_DEVICES": "1"})
    pci = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    assert nvml.nvml_index(0, 4, {**pci, "CUDA_VISIBLE_DEVICES": "2"}) == 2
    assert nvml.nvml_index(0, 4, {**pci, "CUDA_VISIBLE_DEVICES": "GPU-1a2b"}) == "GPU-1a2b"
    assert nvml.nvml_index(0, 1, {"CUDA_VISIBLE_DEVICES": "0"}) == 0
    with pytest.raises(nvml.NvmlUnavailable, match="CUDA_DEVICE_ORDER"):
        nvml.nvml_index(0, 2, {})
    both = {"CUDA_VISIBLE_DEVICES": "3,1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    assert nvml.nvml_index(1, 4, both) == 1
    with pytest.raises(nvml.NvmlUnavailable, match="not in CUDA_VISIBLE_DEVICES"):
        nvml.nvml_index(2, 4, both)
    fake = FakeNvml()
    with nvml.session(lambda: fake) as found:
        assert nvml.handle(found, 0, {"CUDA_VISIBLE_DEVICES": "GPU-1a2b"}) == ("uuid", "GPU-1a2b")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend not available")
def test_the_real_nvidia_ml_py_is_absent_or_names_its_functions():
    """Where nvidia-ml-py is installed (the pod), every function `nvml` calls exists in it."""
    try:
        module = nvml.load()
    except nvml.NvmlUnavailable:
        pytest.skip("nvidia-ml-py not installed (the extra `cuda`)")
    for name in ("nvmlInit", "nvmlShutdown", "nvmlDeviceGetCount", "nvmlDeviceGetHandleByIndex",
                 "nvmlDeviceGetHandleByUUID", "nvmlDeviceGetName", "nvmlSystemGetDriverVersion",
                 "nvmlDeviceGetEnforcedPowerLimit", "nvmlDeviceGetMemoryInfo",
                 "nvmlDeviceGetUUID", "nvmlDeviceGetTemperatureV", "nvmlDeviceGetClockInfo",
                 "nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetUtilizationRates",
                 "nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetPowerUsage",
                 "NVMLError", "NVML_TEMPERATURE_GPU", "NVML_CLOCK_SM"):  # fmt: skip
        assert hasattr(module, name), name
    for bit, name in nvml.CLOCKS_EVENT_REASONS.items():
        words = "".join(p.title() for p in name.split("_"))
        found = getattr(module, "nvmlClocksEventReason" + words, None)
        if found is None:  # board_limit and reliability: only the older prefix
            found = getattr(module, "nvmlClocksThrottleReason" + words)
        assert found == bit, name


def test_seeding_makes_draws_repeat():
    seed_everything(5)
    first = torch.rand(3)
    seed_everything(5)
    assert torch.equal(first, torch.rand(3))
    a = torch.rand(3, generator=make_generator(7, torch.device("cpu")))
    b = torch.rand(3, generator=make_generator(7, torch.device("cpu")))
    assert torch.equal(a, b)


def test_no_test_leaves_a_cuda_variable_set_otherwise_in_this_process():
    for name, value in CUDA_ENVIRONMENT.items():
        assert os.environ.get(name) in (None, value)


def test_cuda_work_refuses_to_start_unless_every_setting_reads_back_as_configured(
    monkeypatch, restored
):
    """`configured` is enforced (owner, 2026-12-03): `select_device` and every run's build
    (`text8_setup.build_run`, `require_configured`) refuse CUDA settings changed after the
    configuration, naming each."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    for name, value in CUDA_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    fake_gpu(monkeypatch)
    assert select_device("cuda") == torch.device("cuda")
    device_module.require_configured(torch.device("cuda"))
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    with pytest.raises(
        RuntimeError, match=r"cudnn_benchmark=True .*cuda_matmul_fp32_precision='tf32'"
    ):
        device_module.require_configured(torch.device("cuda"))
    device_module.require_configured(torch.device("cpu"))  # nothing on the CPU and MPS

    def configure_without_tf32(environ=None):
        torch.backends.cudnn.conv.fp32_precision = "tf32"

    monkeypatch.setattr(device_module, "configure_cuda", configure_without_tf32)
    with pytest.raises(RuntimeError, match="cudnn_conv_fp32_precision='tf32'"):
        select_device("cuda")
