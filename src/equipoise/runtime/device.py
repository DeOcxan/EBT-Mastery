"""Explicit device selection and configuration (docs/numerics.md; method.md section 26.12): the one
place where a run's device is chosen and, on CUDA, configured.

There is no automatic choice and no fallback: an unknown name is a ValueError, and a backend that
is not available a RuntimeError, so that a run never silently changes device.

On CUDA, `select_device` applies, before any work on the device, these settings (method.md D14,
section 26.12):

- `torch.use_deterministic_algorithms(True)`: "operations will use deterministic algorithms when
  available, and if only nondeterministic algorithms are available they will throw a
  RuntimeError when called" (its docstring, torch 2.15); `warn_only` stays False, so an
  operation without a deterministic implementation stops the run, never runs silently;
- `torch.backends.cudnn.benchmark = False` and `torch.backends.cudnn.deterministic = True`;
- CUBLAS_WORKSPACE_CONFIG=:4096:8 (`CUBLAS_WORKSPACE`, whose source is quoted there): set here if
  absent and CUDA not yet initialized; a different value, or CUDA initialized before it was set,
  is an error;
- no TF32, through PyTorch 2.15's `fp32_precision` settings alone (`FP32_PRECISION_SETTINGS`,
  all "ieee"); the older `allow_tf32` flags and `set_float32_matmul_precision` are neither set
  nor read: "We suggest to use the new settings for better control. And we do not support to use
  mix of old and new settings." (PyTorch 2.15, CUDA semantics, "TensorFloat-32 (TF32) on Ampere
  (and later) devices");
- TRITON_DEFAULT_FP_FUSION=1 (`TRITON_FP_FUSION`, whose source is quoted there), set as
  CUBLAS_WORKSPACE_CONFIG is, so that the kernels PyTorch compiles through Triton never run on
  an unset default;
- the variables that override those settings from the environment must be unset (`OVERRIDES`).

`device_settings` reads them back, with the GPU's identity (`gpu_identity`: name, SM count,
compute capability, CUDA and cuDNN; the UUID and the driver are recorded beside it, never
compared), the CUDA architectures torch was built for
(`require_supported_architecture`), the environment variables that change how CUDA runs
(`RECORDED_VARIABLES`) and NVML's stamp (`nvml.stamp`), for the stamp of a run and the conditions
of a timing. The CPU and MPS are selected as before: nothing of this applies to them, and their
settings record is their device type and the host's CPU (`host_cpu`), which every record holds.
"""

import json
import os
import platform
from pathlib import Path

import torch
import torch.utils.deterministic

from equipoise.runtime import nvml

DEVICES = ("cpu", "mps", "cuda")
CUBLAS_WORKSPACE_VARIABLE, CUBLAS_WORKSPACE = "CUBLAS_WORKSPACE_CONFIG", ":4096:8"
"""The cuBLAS workspace setting that makes cuBLAS deterministic (NVIDIA cuBLAS 13.2, "Results
reproducibility"; docs/numerics.md [S8]). cuBLAS reads it when it allocates its workspace;
`configure_cuda` requires it before CUDA initializes, which is earlier, so that no workspace is
ever allocated without it."""
TRITON_FP_FUSION_VARIABLE, TRITON_FP_FUSION = "TRITON_DEFAULT_FP_FUSION", "1"
"""Triton's floating-point fusion (multiply-add to FMA), kept as the pinned Triton 3.9.0 has it by
default: "Triton 3.10 will turn off implicit floating-point fusion (multiply-add to FMA) by
default. In 3.9, fusion stays on, and Triton warns once per process when it compiles a kernel
that does not set `enable_fp_fusion`. Set `TRITON_DEFAULT_FP_FUSION=0` to adopt the 3.10 default
now, or `=1` to keep fusion and silence the warning." (Triton 3.9.0 release notes). PyTorch 2.15
computes an outer-product `aten::bmm` on CUDA with such a kernel
(`torch/_native/ops/bmm_outer_product`; method.md section 26.12)."""
CUDA_ENVIRONMENT = {
    CUBLAS_WORKSPACE_VARIABLE: CUBLAS_WORKSPACE,
    TRITON_FP_FUSION_VARIABLE: TRITON_FP_FUSION,
}
"""The environment variables every CUDA process of this project runs with (`cuda_environment`)."""
FP32_PRECISION = "ieee"
"""The `fp32_precision` of every setting: "`ieee` uses FP32 for internal computation, while
`tf32` allows TF32 for internal computation" (PyTorch 2.15, CUDA semantics, TF32 section)."""
FP32_PRECISION_SETTINGS = {
    "fp32_precision": ("", None),
    "cuda_matmul_fp32_precision": ("cuda", "matmul"),
    "cudnn_fp32_precision": ("cudnn", None),
    "cudnn_conv_fp32_precision": ("cudnn", "conv"),
    "cudnn_rnn_fp32_precision": ("cudnn", "rnn"),
}
"""The five `fp32_precision` settings of PyTorch 2.15's TF32 section, by their recorded name:
`torch.backends.fp32_precision`, `torch.backends.cuda.matmul.fp32_precision`,
`torch.backends.cudnn.fp32_precision`, `torch.backends.cudnn.conv.fp32_precision` and
`torch.backends.cudnn.rnn.fp32_precision`, as (backend, operator) under `torch.backends`."""
OVERRIDES = (
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE", "TRITON_FORCE_DISABLE_FP_FUSION",
)  # fmt: skip
"""Environment variables that override the settings, refused when set to any value:
TORCH_ALLOW_TF32_CUBLAS_OVERRIDE "If set to `1`, forces TF32 enablement, overrides
`set_float32_matmul_precision` setting." and NVIDIA_TF32_OVERRIDE "If set to `0`, disables TF32
globally across all kernels, overriding all PyTorch settings." (PyTorch 2.15, CUDA Environment
Variables); TRITON_FORCE_DISABLE_FP_FUSION, which "disables implicit fusion even for kernels that
request it" (Triton 3.9.0 release notes). Any value is refused, so that what runs is what the
recorded settings say."""
RECORDED_VARIABLES = (
    "CUDA_LAUNCH_BLOCKING", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF",
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
)  # fmt: skip
"""Environment variables of PyTorch 2.15's "CUDA Environment Variables" recorded with a CUDA run
(null when unset): how CUDA calls synchronize, how the caching allocator is configured, and which
GPUs CUDA sees, in which order."""
RUNPOD_VARIABLES = ("RUNPOD_POD_ID", "RUNPOD_DC_ID", "RUNPOD_GPU_COUNT", "RUNPOD_CPU_COUNT")
"""The pod's identity on RunPod (RunPod documentation, "Environment variables"), recorded when
present, never part of the platform's identity."""


def select_device(name: str) -> torch.device:
    """The requested device, configured on CUDA (`configure_cuda`), its architecture among those
    torch was built for (`require_supported_architecture`).

    Raises ValueError for an unknown name and RuntimeError when MPS or CUDA is requested but not
    available, so that a run never silently changes device.
    """
    if name not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {name!r}")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("the MPS backend is not available on this machine")
    if name == "cuda":
        configure_cuda()
        require_configured(torch.device(name))
        require_supported_architecture(torch.cuda.current_device())
    return torch.device(name)


def precision_holder(backend: str, operator: str | None):
    """The object of `torch.backends` whose `fp32_precision` is the setting (backend, operator)
    of `FP32_PRECISION_SETTINGS`."""
    holder = torch.backends if not backend else getattr(torch.backends, backend)
    return holder if operator is None else getattr(holder, operator)


def cuda_environment(environ=os.environ) -> dict[str, str]:
    """`CUDA_ENVIRONMENT`; ValueError when `environ` holds another value of one of them."""
    for name, value in CUDA_ENVIRONMENT.items():
        if environ.get(name, value) != value:
            raise ValueError(f"{name}={environ[name]!r}; this project runs with {value!r}")
    return dict(CUDA_ENVIRONMENT)


def configure_cuda(environ=os.environ) -> None:
    """Apply the CUDA settings of the module docstring; RuntimeError when CUDA is not available,
    when an override is set (`OVERRIDES`) or when CUDA was initialized before a variable
    of `CUDA_ENVIRONMENT` was set, ValueError when one holds another value."""
    if not torch.cuda.is_available():
        raise RuntimeError("the CUDA backend is not available on this machine")
    overrides = [f"{name}={environ[name]!r}" for name in OVERRIDES if name in environ]
    if overrides:
        raise RuntimeError(f"{', '.join(overrides)} set: it overrides the CUDA settings; unset it")
    for name, value in cuda_environment(environ).items():
        if name not in environ and torch.cuda.is_initialized():
            raise RuntimeError(
                f"CUDA was initialized before {name} was set: set {name}={value} before CUDA "
                "initializes"
            )
        environ[name] = value
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for backend, operator in FP32_PRECISION_SETTINGS.values():
        precision_holder(backend, operator).fp32_precision = FP32_PRECISION


def cuda_settings(environ=os.environ) -> dict:
    """The CUDA settings as PyTorch reports them now, and the variables of `CUDA_ENVIRONMENT`."""
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cublas_workspace_config": environ.get(CUBLAS_WORKSPACE_VARIABLE),
        "triton_default_fp_fusion": environ.get(TRITON_FP_FUSION_VARIABLE),
        **{name: precision_holder(*where).fp32_precision
           for name, where in FP32_PRECISION_SETTINGS.items()},
    }  # fmt: skip


CONFIGURED = {
    "deterministic_algorithms": True,
    "deterministic_warn_only": False,
    "cudnn_benchmark": False,
    "cudnn_deterministic": True,
    "cublas_workspace_config": CUBLAS_WORKSPACE,
    "triton_default_fp_fusion": TRITON_FP_FUSION,
    **dict.fromkeys(FP32_PRECISION_SETTINGS, FP32_PRECISION),
}
"""The CUDA settings `configure_cuda` applies, as `cuda_settings` reads them back."""


def configured(settings: dict) -> bool:
    """Whether `cuda_settings` are those `configure_cuda` applies (`CONFIGURED`)."""
    return settings == CONFIGURED


def require_configured(device: torch.device) -> None:
    """Before any work on CUDA: RuntimeError naming every setting that does not read back as
    `configure_cuda` applied it (owner, 2026-12-03: CUDA work never starts on other settings;
    method.md section 26.12). Nothing on the CPU and MPS."""
    if device.type != "cuda":
        return
    found = cuda_settings()
    wrong = {name: value for name, value in found.items() if CONFIGURED[name] != value}
    if wrong:
        listed = ", ".join(f"{n}={v!r} (configured {CONFIGURED[n]!r})" for n, v in wrong.items())
        raise RuntimeError(f"CUDA does not run as configured: {listed}; select it by select_device")


def kernel_architecture(capability: tuple[int, int], built: list[str]) -> str | None:
    """The architecture of the code a device of compute capability `capability` runs from a torch
    built for `built` (`torch.cuda.get_arch_list`): the highest sm_XY of the same major
    revision and a minor revision at most the device's, since "a cubin object generated for
    compute capability X.y will only execute on devices of compute capability X.z where z≥y"
    (CUDA C++ Programming Guide 13.2.2, section 6.1.2, "Binary Compatibility"); None when none
    is. torch 2.15's CUDA 13.2 wheels for x86_64 are built for sm_75, 80, 86, 90, 100 and 120
    (`PYTORCH_RELEASES_CODE_CC` in `torch/cuda/__init__.py`), so an RTX 4090 (8.9) runs sm_86."""
    major, minor = capability
    found = []
    for name in built:
        if name.startswith("sm_"):
            code = int(name.removeprefix("sm_").removesuffix("a").removesuffix("f"))
            if code // 10 == major and code % 10 <= minor:
                found.append((code, name))
    return max(found)[1] if found else None


def require_supported_architecture(index: int) -> str:
    """The architecture of the code the CUDA device `index` runs (`kernel_architecture`);
    RuntimeError when torch was built for none it can run (`torch.cuda.get_arch_list`, "Return
    list CUDA architectures this library was compiled for.", torch 2.15), so that no run starts
    on a GPU without kernels for it."""
    capability, built = torch.cuda.get_device_capability(index), torch.cuda.get_arch_list()
    found = kernel_architecture(capability, built)
    if found is None:
        raise RuntimeError(
            f"this GPU has compute capability {capability[0]}.{capability[1]}; this torch was "
            f"built for {built}, none of which it can run"
        )
    return found


GPU_FIELDS = ("name", "sm_count", "compute_capability", "cuda", "cudnn")
"""The GPU's identity: what a record or checkpoint must share with the current run on CUDA
(owner, 2026-12-03: runs may move between RTX 4090 hosts). NVIDIA cuBLAS 13.2.2, section 2.1.4,
"Results reproducibility": "By design, all cuBLAS API routines from a given toolkit version,
generate the same bit-wise results at every run when executed on GPUs with the same architecture
and the same number of SMs", and bit-wise reproducibility is "not guaranteed across toolkit
versions". So the architecture (the compute capability), the SM count, the GPU's model (its
name) and the CUDA and cuDNN versions torch runs, which come pinned inside the torch wheel
(requirements-cuda.txt). The driver is not among them: the RTX 4090 runs the wheel's
precompiled sm_86 code (`kernel_architecture`), never code the driver compiles from PTX. The
GPU's UUID and the driver version are recorded in every record (`device_settings`: `gpu_uuid`,
`nvml`), never compared, so that a run moved to another host of the same GPU shows in its
records without being refused."""


def gpu_identity(settings: dict) -> dict | None:
    """The GPU a run used, from its settings record (`device_settings`): `GPU_FIELDS`, null where
    the record lacks one; None for the CPU and MPS."""
    if settings.get("type") != "cuda":
        return None
    return {"name": settings.get("gpu_name"), "sm_count": settings.get("sm_count"),
            "compute_capability": settings.get("compute_capability"),
            "cuda": settings.get("cuda"), "cudnn": settings.get("cudnn")}  # fmt: skip


def same_gpu(recorded: dict | None, current: dict | None) -> bool:
    """Whether two GPU identities (`gpu_identity`, or a Stage 1 invocation's) name the same GPU:
    both None (the CPU, MPS), or the same fields (`GPU_FIELDS`), each not null and equal. A null
    field is a mismatch, never null == null: a GPU whose SM count could not be read is not known
    to be the same; so is a field one of them lacks or has beyond the other (a record made
    before the identity changed)."""
    if recorded is None or current is None:
        return recorded is None and current is None
    return set(recorded) == set(current) and all(
        value is not None and recorded[name] == value for name, value in current.items()
    )


def platform_identity(settings: dict, torch_version: str) -> dict:
    """What a record or a checkpoint must share with the current run to be reused or resumed
    (owner, 2026-12-03: no record is reused or resumed on any mismatch; "Completely reproducible
    results are not guaranteed across PyTorch releases, individual commits, or different
    platforms", PyTorch 2.15 Reproducibility notes): the torch version, the device type, the
    GPU's identity (`gpu_identity`, the same GPU model on any host) and, on CUDA, the settings
    (`cuda_settings`)."""
    return {"torch": torch_version, "device_type": settings.get("type"),
            "gpu": gpu_identity(settings), "settings": settings.get("settings")}  # fmt: skip


def platform_differences(recorded: dict, current: dict) -> list[str]:
    """The fields of two platform identities (`platform_identity`) that differ: the GPU by
    `same_gpu`, the others by equality. The one comparison of platforms of every stage."""
    return [
        name for name in current
        if not (same_gpu(recorded.get(name), current[name]) if name == "gpu"
                else recorded.get(name) == current[name])
    ]  # fmt: skip


def same_gpu_texts(recorded: str | None, current: str) -> bool:
    """`same_gpu` of two GPU identities kept as JSON texts (a checkpoint's provenance)."""
    return recorded is not None and same_gpu(json.loads(recorded), json.loads(current))


CPUINFO = Path("/proc/cpuinfo")
"""Linux's "collection of CPU and system architecture dependent items, for each supported
architecture a different list", from which "The lscpu(1) command gathers its information"
(proc_cpuinfo(5))."""


def cpu_model(cpuinfo: Path | None = None) -> str:
    """The model of the host's CPU: the first "model name" of /proc/cpuinfo (x86 Linux), else what
    Python knows of the processor or the architecture (`platform.processor`, of which "many
    platforms do not provide this information or simply return the same value as for
    machine()", Python 3.12). `cpuinfo` is `CPUINFO` unless given."""
    cpuinfo = CPUINFO if cpuinfo is None else cpuinfo
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "model name" and value.strip():
                return value.strip()
    return platform.processor() or platform.machine()


def host_cpu() -> dict:
    """The host's CPU model (`cpu_model`) and its number of logical CPUs (`os.cpu_count`, "the
    number of logical CPUs in the system"; in a container the host's, not the container's share),
    recorded with every device and never compared (`platform_identity` leaves it out): on small
    models the time of a step can depend on the CPU that launches the GPU's work (owner,
    2026-12-31)."""
    return {"model": cpu_model(), "logical_cpus": os.cpu_count()}


def device_settings(device: torch.device, environ=os.environ) -> dict:
    """The record of a device's configuration: its type, the host's CPU (`host_cpu`) and, on
    CUDA, the settings
    (`cuda_settings`, and whether they are the configured ones), the GPU's name, UUID, SM count
    and compute capability (`torch.cuda.get_device_properties`), the CUDA architectures torch was
    built for and the one whose code this GPU runs (`kernel_architecture`), the CUDA and cuDNN
    versions PyTorch was built with and runs,
    `torch.utils.deterministic.fill_uninitialized_memory`, the environment variables of
    `RECORDED_VARIABLES` and those of `RUNPOD_VARIABLES` that are set, and NVML's stamp
    (`nvml.stamp`: the name, driver, enforced power limit and memory, or nulls with the
    reason)."""
    if device.type != "cuda":
        return {"type": device.type, "host_cpu": host_cpu()}
    index = device.index if device.index is not None else torch.cuda.current_device()
    settings = cuda_settings(environ)
    properties = torch.cuda.get_device_properties(index)
    return {
        "type": "cuda",
        "host_cpu": host_cpu(),
        "index": index,
        "settings": settings,
        "configured": configured(settings),
        "gpu_name": torch.cuda.get_device_name(index),
        "gpu_uuid": str(properties.uuid),
        "sm_count": int(properties.multi_processor_count),
        "compute_capability": f"{properties.major}.{properties.minor}",
        "arch_list": torch.cuda.get_arch_list(),
        "kernel_architecture": kernel_architecture(
            (properties.major, properties.minor), torch.cuda.get_arch_list()
        ),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "fill_uninitialized_memory": bool(torch.utils.deterministic.fill_uninitialized_memory),
        "environment": {name: environ.get(name) for name in RECORDED_VARIABLES},
        "runpod": {name: environ[name] for name in RUNPOD_VARIABLES if name in environ},
        "nvml": nvml.stamp(index),
    }
