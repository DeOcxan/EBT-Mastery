"""The CUDA platform of v1.1, checked on any machine (method.md section 26.12): what the Stage 1
tools read and record on CUDA (`tools/v11_budget/machine.py`), the schema of CUDA records, M1b on
a pod, the energy check on CUDA, and the devices each experiment accepts. The checks that need a
GPU are in `tests/test_cuda.py` (marker `cuda`)."""

import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from equipoise.experiments import cli
from equipoise.runtime import nvml
from equipoise.runtime.device import CUDA_ENVIRONMENT
from tools import energy
from tools.measurement import PARENT_VARIABLE
from tools.tool_fingerprint import tool_fingerprint
from tools.v11_budget import common, compare, energy_check, machine, project, schema
from tools.v11_budget.__main__ import parse as v11_main_parse

GPU_READING = {"temperature_celsius": 64, "sm_clock_mhz": 2520, "clocks_event_reasons": [],
               "thermal_slowdown": False, "throttled": False, "unread": {},
               "reason": None}  # fmt: skip
MPS_READING = {"level": 2, "name": "heavy", "reason": None}


# The machine a timing runs on


def test_cuda_reads_nvmls_thermal_state_and_the_cpu_null_with_its_reason(monkeypatch):
    """v1.1 is timed on CUDA only (owner, 2026-12-31): the thermal state is NVML's, under one key;
    on the CPU its fields are null with the reason. Before, the CPU and MPS read the macOS thermal
    pressure level, under another key."""
    monkeypatch.setattr(machine.nvml, "thermal", lambda index: {**GPU_READING, "index": index})
    assert machine.thermal("cuda:1")["index"] == 1
    assert machine.THERMAL_KEY == "gpu_thermal"
    cpu = machine.thermal("cpu")
    assert set(cpu) == schema.GPU_READING and cpu["temperature_celsius"] is None
    assert cpu["reason"] == "read on CUDA only, not on cpu"
    assert not hasattr(machine, "thermal_pressure")
    assert (
        machine.thermal_label({**GPU_READING, "thermal_slowdown": True, "throttled": True})
        == "64 °C thermal slowdown"
    )
    assert machine.thermal_label({**GPU_READING, "throttled": True}) == "64 °C throttled"
    assert machine.thermal_label(cpu) == "unknown"


@pytest.mark.parametrize(("variable", "value", "other"), [
    ("CUBLAS_WORKSPACE_CONFIG", ":4096:8", ":16:8"), ("TRITON_DEFAULT_FP_FUSION", "1", "0"),
])  # fmt: skip
def test_a_cuda_child_gets_the_cuda_variables_and_no_mps_limit(monkeypatch, variable, value, other):
    for name in CUDA_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    env = machine.child_environment("cuda")
    assert env[variable] == value and PARENT_VARIABLE in env
    assert "PYTORCH_MPS_HIGH_WATERMARK_RATIO" not in env
    assert variable not in machine.child_environment("cpu")
    monkeypatch.setenv(variable, other)
    with pytest.raises(ValueError, match=f"{variable}='{other}'"):
        machine.child_environment("cuda")


def test_memory_json_holds_the_one_free_memory_and_is_never_resumed_on_another_device(
    monkeypatch, tmp_path
):
    """memory.json's memory is `runtime.memory.free_memory`, the definition the conditions of
    every timing use too (owner, 2026-12-31): NVML's on CUDA, null with the reason on the CPU."""
    from equipoise.metrics import latency
    from equipoise.runtime import memory

    found = {"total_bytes": 24, "free_bytes": 20, "used_bytes": 4, "unread": {}, "reason": None}
    monkeypatch.setattr(memory.nvml, "memory", lambda index: {**found, "index": index})
    record = machine.memory_record("cuda:1", 1800.0)
    assert record["device"] == "cuda" and record["gpu_memory"]["free_bytes"] == 20
    assert record["gpu_memory"]["index"] == 1
    assert machine.free_memory is memory.free_memory is latency.free_memory
    (tmp_path / "memory.json").write_text(json.dumps(record))
    assert schema.problems(tmp_path) == []
    machine.check_resume(record, "cuda")
    with pytest.raises(ValueError, match="on 'cuda', not 'cpu'"):
        machine.check_resume(record, "cpu")
    old_mac = {"high_watermark_ratio": "1.0", "low_watermark_ratio": "0.8", "free_percent": 60}
    with pytest.raises(ValueError, match="on None, not 'cuda'"):
        machine.check_resume(old_mac, "cuda")
    (tmp_path / "memory.json").write_text(json.dumps(old_mac))
    assert len(schema.problems(tmp_path)) == 1


# The schema of CUDA records, and the comparison of two M1 runs


def hardware_line(key, thermal_key, reading, median=1.0):
    steady = {"window": 10, "threshold": 0.02, "limit": 30, "iterations": 10, "seconds": [],
              "cov": 0.01, "steady": True}  # fmt: skip
    line = dict.fromkeys(schema.LINES["hardware.jsonl"])
    line.update({"key": key, "steady_state": steady, "forward_backward": {"median": median},
                 "conditions": {"device": "cuda", "load_average": [0.1, 0.1, 0.1],
                                thermal_key: {"start": reading, "end": reading}}})  # fmt: skip
    return line


def test_the_schema_takes_cuda_timings_and_refuses_the_macos_thermal_level(tmp_path):
    path = tmp_path / "hardware.jsonl"
    path.write_text(json.dumps(hardware_line("a", "gpu_thermal", GPU_READING)) + "\n")
    assert schema.problems(tmp_path) == []
    both = hardware_line("b", "gpu_thermal", GPU_READING)
    both["conditions"]["thermal_pressure"] = {"start": MPS_READING, "end": MPS_READING}
    path.write_text(json.dumps(both) + "\n")
    assert "thermal level of other fields" in schema.problems(tmp_path)[0]
    path.write_text(json.dumps(hardware_line("b", "thermal_pressure", MPS_READING)) + "\n")
    assert "thermal level of other fields" in schema.problems(tmp_path)[0]
    broken = hardware_line("a", "gpu_thermal", {**GPU_READING, "extra": 1})
    path.write_text(json.dumps(broken) + "\n")
    assert len(schema.problems(tmp_path)) == 1
    # A CUDA timing carries `throttled` (any clocks event reason but GpuIdle) at both ends;
    # before, the reading had no such field and the schema did not ask for it.
    without = {k: v for k, v in GPU_READING.items() if k != "throttled"}
    path.write_text(json.dumps(hardware_line("a", "gpu_thermal", without)) + "\n")
    assert len(schema.problems(tmp_path)) == 1


def test_the_schema_refuses_a_directory_mixing_timings_of_two_device_types(tmp_path):
    """Every timing carries its device's settings (`conditions.device_settings`); a directory
    whose timings ran on two device types, the CPU and CUDA here, is refused. Before, the check
    compared the thermal keys, one since 2026-12-31, so it could no longer fire."""
    lines = []
    for key, kind in (("a", "cuda"), ("b", "cpu")):
        line = hardware_line(key, "gpu_thermal", GPU_READING)
        line["conditions"]["device_settings"] = {"type": kind}
        lines.append(line)
    path = tmp_path / "hardware.jsonl"
    path.write_text(json.dumps(lines[0]) + "\n")
    assert schema.problems(tmp_path) == []
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert schema.problems(tmp_path) == [
        f"{tmp_path}: timings of more than one device type (['cpu', 'cuda']); results are not "
        "guaranteed reproducible across platforms"
    ]


def test_compare_shows_the_gpu_temperatures_and_a_thermal_slowdown():
    hot = {**GPU_READING, "temperature_celsius": 83, "thermal_slowdown": True}
    record = {"conditions": {"gpu_thermal": {"start": GPU_READING, "end": hot}}}
    assert compare.thermal(record) == "64→83! °C"
    assert compare.thermal({"conditions": {"thermal_pressure": {
        "start": MPS_READING, "end": MPS_READING}}}) is None  # fmt: skip


# M1b on a pod


def hardware(family, micro, steps, fb=1.0, optimizer=0.5, flops=100, device="cuda"):
    return {"key": f"{family} {micro} {steps}", "family": family, "dim": 8, "depth": 1,
            "seq": 4, "micro_batch": micro, "steps": steps, "flops_per_micro_batch": flops,
            "forward_backward": {"median": fb}, "optimizer": {"median": optimizer},
            "evaluation": {"median": 0.8} if steps in (None, 4) else None,
            "conditions": {"device": device}}  # fmt: skip


def test_m1b_on_a_pod_prices_hours_and_dollars_without_units():
    """At $0.60 per hour every stage's dollars are its hours × 0.6; no 7-hour units; achieved
    TFLOP/s is the step's FLOPs over its seconds; the whole schedule spans the cheapest and the
    dearest tuning option."""
    ar = project.Step([hardware("autoregressive", 8, None)], 4, 8, None)
    ebt = project.Step([hardware("ebt", 8, k, flops=400) for k in (2, 3, 4)], 4, 8, (2, 3, 4))
    args = v11_main_parse(["project", "out", "--context", "4", "--seeds", "5",
                           "--dollars-per-hour", "0.6"])  # fmt: skip
    choice = project.costs(args, (8, 1), 8, "passes:1", 0.2,
                           {"autoregressive": ar, "ebt": ebt}, [], [])  # fmt: skip
    assert all(set(v) == {"hours", "dollars"} for v in choice["stages"].values())
    assert all(v["dollars"] == pytest.approx(v["hours"] * 0.6) for v in choice["tuning"].values())
    assert choice["families"]["autoregressive"]["achieved_tflops"] == pytest.approx(
        100 / 1.5 / 1e12
    )
    seeds = choice["seeds"]["5"]
    assert "final_units" not in seeds and seeds["final_dollars"] == pytest.approx(
        seeds["final_hours"] * 0.6
    )
    stages = math.fsum(v["hours"] for v in choice["stages"].values())
    tuning = [v["hours"] for v in choice["tuning"].values()]
    low, high = seeds["schedule_hours"]
    assert low == pytest.approx(stages + seeds["final_hours"] + seeds["c5_hours"] + min(tuning))
    assert high == pytest.approx(low - min(tuning) + max(tuning))
    assert seeds["evaluation_priced"] is False and seeds["evaluation_dollars"] is None


def test_m1b_writes_a_pod_projection_and_keeps_the_macs_arguments(tmp_path):
    lines = [hardware("autoregressive", 8, None), *(hardware("ebt", 8, k) for k in (2, 3, 4))]
    (tmp_path / "hardware.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    args = v11_main_parse(["project", str(tmp_path), "--context", "4", "--sizes", "8x1",
                           "--batches", "8", "--seeds", "5",
                           "--dollars-per-hour", "0.6"])  # fmt: skip
    args.command = "project"
    assert project.run(args)
    text = (tmp_path / "projection.md").read_text()
    assert text.startswith("# M1b: the cost of the v1.1 schedule on a pod")
    assert "achieved TFLOP/s" in text and " units " not in text and "$0.600" in text
    mac = v11_main_parse(["project", str(tmp_path)])
    assert "dollars_per_hour" not in project.arguments(mac)
    with pytest.raises(ValueError, match="must be positive"):
        project.rate_of(v11_main_parse(["project", "x", "--dollars-per-hour", "0"]))


def test_m1b_never_prices_records_of_two_platforms_together():
    assert project.platform_of([hardware("ebt", 8, 2), hardware("ebt", 8, 3)]) == "cuda"
    assert project.platform_of([{"key": "old record without conditions"}]) is None
    with pytest.raises(ValueError, match="more than one platform"):
        project.platform_of([hardware("ebt", 8, 2), hardware("ebt", 8, 3, device="mps")])


# The energy check on CUDA


class FakeGpus:
    def __init__(self, supported=True):
        self.supported, self.counter = supported, 1_000_000

    def supports_get_total_energy_consumption(self, index):
        return self.supported

    def get_total_energy_consumption(self, index):
        self.counter += 4_500  # mJ per reading
        return self.counter


def test_the_gpu_energy_is_the_counters_difference_or_null_without_the_counter():
    gpu = energy.GpuEnergy(0, lambda: FakeGpus(), lambda: 1)
    record = gpu.end(gpu.begin())
    assert record == {"gpu_mj": 4_500, "reason": None}
    without = energy.GpuEnergy(0, lambda: FakeGpus(supported=False), lambda: 1)
    record = without.end(without.begin())
    assert record["gpu_mj"] is None and "instantaneous power is not used" in record["reason"]

    def missing():
        raise ImportError("No module named 'zeus'")

    assert "No module named 'zeus'" in energy.GpuEnergy(0, missing, lambda: 1).reason
    # Two GPUs in the machine, CUDA's default order: Zeus and NVML may name different GPUs.
    two = energy.GpuEnergy(0, lambda: FakeGpus(), lambda: 2)
    assert two.gpus is None and "CUDA_DEVICE_ORDER is not PCI_BUS_ID" in two.reason


def test_the_energy_check_on_cuda_has_no_system_reading_nor_its_checks():
    """The GPU's load above idle is checked alone, from the counter; the checks of the Mac's
    system power (the I/O registry, a battery) are gone with it (owner, 2026-12-31)."""
    phases = {p: {"gpu_mw": c} for p, c in (("idle_before", 20.0), ("load", 300_000.0),
                                             ("idle_after", 25.0))}  # fmt: skip
    found = energy_check.checks(phases, None)
    assert set(found) == {"load_above_idle", "counter_consistent"}
    assert found["load_above_idle"]["passed"] is True
    assert found["load_above_idle"]["gpu_idle_mw"] == pytest.approx(22.5)
    for gone in ("NOT_APPLICABLE", "no_system_reading", "ChipEnergy", "read_battery"):
        assert not hasattr(energy, gone)
    phases["load"]["gpu_mw"] = None
    assert energy_check.checks(phases, None)["load_above_idle"]["passed"] is False


PROBE_MW, PROBE_SECONDS = 332_000, 60.0
"""The load of the probe on the RTX 4090 (method.md section 26.11): 332 W over 60 s."""


def probe_check(ratio: float) -> dict:
    """`counter_check` of a constant power polled every 0.1 s over the probe's span, and a counter
    whose difference is `ratio` times its integral."""
    step = energy.POWER_POLL_SECONDS
    samples = [(i * step, PROBE_MW) for i in range(round(PROBE_SECONDS / step) + 1)]
    counter = {"gpu_mj": round(ratio * PROBE_MW * PROBE_SECONDS), "reason": None}
    return energy.counter_check(samples, counter)


@pytest.mark.parametrize(("ratio", "consistent"), [
    (0.9997, True), (1.01, True), (0.99, True), (0.94, False), (1.06, False), (0.8922, False),
])  # fmt: skip
def test_the_counter_is_judged_against_the_integrated_power_with_nvml_accuracy(ratio, consistent):
    """`counter_check`: the counter's difference over the power integrated by the trapezoid rule,
    consistent within NVML's ±5% (`POWER_ACCURACY`): the probe with the counter read at the ends
    (0.9997) and a counter within 1% pass; a counter beyond 5% fails, as the one polled every
    0.1 s did (0.8922)."""
    assert energy.POWER_ACCURACY == 0.05
    counter = probe_check(ratio)
    assert counter["integrated_power_mj"] == pytest.approx(PROBE_MW * PROBE_SECONDS, rel=1e-9)
    assert counter["ratio"] == pytest.approx(ratio, rel=1e-6)
    assert counter["counter_consistent"] is consistent and counter["reason"] is None
    phases = {p: {"gpu_mw": c} for p, c in (("idle_before", 20.0), ("load", 300_000.0),
                                             ("idle_after", 25.0))}  # fmt: skip
    found = energy_check.checks(phases, counter)
    assert found["counter_consistent"]["passed"] is consistent
    assert energy_check.verdict(found) == ("passed" if consistent else "failed")


def test_the_counter_is_not_judged_without_its_energy_or_two_power_readings():
    unread = energy.counter_check([(0.0, 1), (1.0, 1)], {"gpu_mj": None, "reason": "no window"})
    assert not unread["counter_consistent"] and unread["reason"] == "no window"
    single = energy.counter_check([(0.0, 1)], {"gpu_mj": 5, "reason": None})
    assert not single["counter_consistent"] and "fewer than two" in single["reason"]
    idle = energy.counter_check([(0.0, 0), (1.0, 0)], {"gpu_mj": 5, "reason": None})
    assert not idle["counter_consistent"] and "no power integrated" in idle["reason"]


class LossyGpu:
    """A GPU at a constant 300 W whose cumulative counter loses 2 J at every read, about what each
    read costs on a consumer GPU ([Energy meters]), on a clock that only `sleep` advances. It
    is NVML (`power_reader`'s module) and Zeus's GPUs (`GpuEnergy`'s) at once, and counts the
    reads of its counter."""

    def __init__(self, seconds):
        self.now, self.seconds, self.counter_reads, self.check = 0.0, seconds, 0, None

    def sleep(self, seconds):
        self.now += seconds
        if self.now >= self.seconds:
            self.check.stop()

    def get_total_energy_consumption(self, index):
        self.counter_reads += 1
        return 300_000 * self.now - 2_000 * (self.counter_reads - 1)

    def supports_get_total_energy_consumption(self, index):
        return True

    @contextmanager
    def power(self):
        yield lambda: (self.now, 300_000)


def test_the_counter_check_reads_the_counter_only_at_the_two_ends_of_its_span():
    """`CounterCheck.run` over 60 s: the counter is read exactly twice and the power every 0.1 s,
    so that a counter that loses energy at each read agrees with the power. Before, the check read
    the counter with every power poll, and every 5 ms for the first 5 s: about 1500 reads over
    this span, a counter far below the power (on the RTX 4090, a ratio of 0.89)."""
    gpu = LossyGpu(60.0)
    gpu.check = energy.CounterCheck(energy.GpuEnergy(0, lambda: gpu, lambda: 1), gpu.power,
                                    gpu.sleep)  # fmt: skip
    gpu.check.run()
    assert gpu.counter_reads == 2
    found = gpu.check.result()
    assert found["polls"] == pytest.approx(601, abs=1)
    assert found["counter_consistent"] and found["ratio"] == pytest.approx(1.0, abs=0.001)


def test_an_nvml_that_cannot_be_read_makes_the_counter_check_inconsistent_with_the_reason():
    @contextmanager
    def broken():
        raise nvml.NvmlUnavailable("nvmlInit failed: Driver Not Loaded")
        yield

    gpu = LossyGpu(1.0)
    failed = energy.CounterCheck(energy.GpuEnergy(0, lambda: gpu, lambda: 1), broken)
    failed.run()
    assert not failed.result()["counter_consistent"]
    assert "Driver Not Loaded" in failed.result()["reason"]


def test_an_unexpected_exception_mid_run_ends_the_counter_check_as_not_consistent():
    """A poll that raises an exception NVML's wrapper does not (here a `KeyError`) after 7 s, in
    the counter check's thread: `run` returns, the exception is recorded with its type and
    message, and the partial span has no ratio."""
    gpu = LossyGpu(60.0)

    def read():
        if gpu.now > 7.0:
            raise KeyError("power")
        return gpu.now, 300_000

    @contextmanager
    def reader():
        yield read

    check = energy.CounterCheck(energy.GpuEnergy(0, lambda: gpu, lambda: 1), reader, gpu.sleep)
    check.run()
    assert len(check.samples) > 2
    found = check.result()
    assert found["counter_consistent"] is False and found["ratio"] is None
    assert found["reason"] == "KeyError: 'power'"


def test_the_power_reader_reads_the_power_and_never_the_energy_counter():
    """The NVML module here has no energy counter: reading it would raise."""
    module = SimpleNamespace(
        nvmlInit=lambda: None, nvmlShutdown=lambda: None, nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda index: index, NVMLError=RuntimeError,
        nvmlDeviceGetPowerUsage=lambda device: 52_000,
    )  # fmt: skip
    with energy.power_reader(0, lambda: module) as read:
        (first, power), (second, _) = read(), read()
    assert power == 52_000 and second >= first


@pytest.mark.parametrize("variable", energy.ZEUSD_VARIABLES)
def test_the_energy_check_refuses_to_start_when_zeus_would_read_through_its_daemon(
    tmp_path, monkeypatch, variable
):
    """ZEUSD_SOCK_PATH or ZEUSD_HOST_PORT set (Zeus 0.17.0, `zeus/utils/zeusd.py`): the CUDA
    energy check refuses before any wait or work, and the output directory stays as it was;
    before, neither was looked at."""
    monkeypatch.setenv(variable, "/tmp/zeusd.sock")
    with pytest.raises(RuntimeError, match=variable):
        energy.require_no_zeusd()
    settled = []
    monkeypatch.setattr(energy_check, "settle_for", lambda *a: settled.append(a))
    args = argparse.Namespace(
        output=tmp_path, dry_run=True, idle_seconds=1, load_seconds=1, settle_minutes=0,
        max_hours=None, device="cuda", settle_load=1.5, command="energy-check",
    )  # fmt: skip
    with pytest.raises(RuntimeError, match=variable):
        energy_check.run(args)
    assert settled == [] and list(tmp_path.iterdir()) == []


def test_a_cuda_recorder_records_the_gpu_window_and_the_gpu_thermal_state():
    ticks = iter(range(100))
    recorder = energy_check.Recorder(
        1.0, energy.GpuEnergy(0, lambda: FakeGpus(), lambda: 1), lambda: GPU_READING,
        clock=lambda: float(next(ticks)), sleep=lambda s: None,
    )  # fmt: skip
    runs = iter([True, False])
    recorder.phase("idle_before", lambda: next(runs))
    (interval,) = recorder.intervals
    assert interval["gpu"]["gpu_mj"] == 4_500 and interval["gpu_thermal"] == GPU_READING
    assert set(interval) == {"index", "phase", "start_seconds", "seconds", "gpu", "gpu_thermal"}


# The devices of the experiments


def test_v1_0_stays_on_the_cpu_and_mps_and_v1_1_takes_cuda():
    v1_0 = cli.experiment_parser("text_lm", "v1.0")
    with pytest.raises(SystemExit):
        v1_0.parse_args(["--tier", "fast", "--device", "cuda"])
    assert v1_0.parse_args(["--tier", "fast", "--device", "mps"]).device == "mps"
    from equipoise.experiments import text8_common

    parser = text8_common.parser("text8_lm", "v1.1", ["tune"])
    assert next(a for a in parser._actions if a.dest == "device").choices == ["cpu", "cuda"]
    with pytest.raises(ValueError, match="outside"):
        cli.experiment_parser("x", "y", devices=("tpu",))


def test_every_stage_1_timing_subcommand_takes_cuda_by_default_and_never_mps():
    """v1.1 runs on CUDA only (owner, 2026-12-31): each timing subcommand defaults to CUDA, takes
    the CPU for the tests and refuses MPS, as the v1.1 text8 experiments do. Before, each
    defaulted to MPS and took it."""
    for argv in (["measure", "out"], ["latency", "out"], ["energy-check", "out"]):
        assert v11_main_parse(argv).device == "cuda"
        assert v11_main_parse([*argv, "--device", "cpu"]).device == "cpu"
        with pytest.raises(SystemExit):
            v11_main_parse([*argv, "--device", "mps"])
        assert not hasattr(v11_main_parse(argv), "high_watermark_ratio")


# A Stage 1 directory never mixes two codes or two platforms (owner, 2026-12-03)


def test_a_stage_1_invocation_of_other_code_or_platform_is_refused_before_any_work(tmp_path):
    from tools.v11_budget.__main__ import main

    out = tmp_path / "stage1"
    out.mkdir()
    platform = machine.invocation_platform("cpu")
    assert platform == {"torch": torch.__version__, "device_type": "cpu", "gpu": None}
    base = {"argv": [], "version": "0", "started": "t"}
    for live, message in (
        ({**base, "code_fingerprint": "older"}, "by other code"),
        ({**base, "code_fingerprint": tool_fingerprint("tools.v11_budget.flops"),
          "platform": {**platform, "device_type": "mps"}}, "on another platform"),
    ):  # fmt: skip
        (out / "command.json").write_text(json.dumps({"flops": [live]}))
        before = sorted(p.name for p in out.iterdir())
        with pytest.raises(ValueError, match=message):
            main(["flops", str(out), "--sizes", "8x1", "--head-width", "4", "--context", "8",
                  "--steps", "2"])  # fmt: skip
        assert sorted(p.name for p in out.iterdir()) == before
        assert json.loads((out / "command.json").read_text()) == {"flops": [live]}
    discarded = {**base, "code_fingerprint": "older",
                 "discarded": {"reason": "r", "moved_to": "x", "by": "t"}}  # fmt: skip
    (out / "command.json").write_text(json.dumps({"flops": [discarded]}))
    assert main(["flops", str(out), "--sizes", "8x1", "--head-width", "4", "--context", "8",
                 "--steps", "2"]) == 0  # fmt: skip
    recorded = json.loads((out / "command.json").read_text())["flops"]
    assert recorded[-1]["platform"] == platform and schema.problems(out) == []


STAGE1_GPU = {"name": "NVIDIA GeForce RTX 4090", "sm_count": 128, "compute_capability": "8.9",
              "cuda": "13.2", "cudnn": 92600}  # fmt: skip


def test_a_cuda_invocation_records_the_gpu_identity_read_in_a_child_process():
    """On CUDA the invocation's platform carries the GPU identity of every record
    (`runtime.device.gpu_identity`: name, SM count, compute capability, CUDA, cuDNN), read by a
    child process (`machine.GPU_PROBE`) so that the parent holds no CUDA context; no UUID and no
    driver. Before, it was NVML's name, UUID and driver, without the SM count or the
    architecture."""
    calls = []

    def run(command, **options):
        calls.append(command)
        return SimpleNamespace(stdout="a line before\n" + json.dumps(STAGE1_GPU) + "\n")

    assert machine.invocation_gpu(1, run) == STAGE1_GPU
    assert calls[0][1:] == ["-c", machine.GPU_PROBE, "1"]
    platform = machine.invocation_platform("cuda:1", gpu=lambda index: {**STAGE1_GPU})
    assert platform == {"torch": torch.__version__, "device_type": "cuda", "gpu": STAGE1_GPU}


@pytest.mark.parametrize(
    ("change", "refused"),
    [({}, False), ({"sm_count": 114}, True), ({"compute_capability": "9.0"}, True),
     ({"name": "NVIDIA GeForce RTX 5090"}, True), ({"cuda": "13.0"}, True),
     ({"cudnn": 91000}, True), ({"sm_count": None}, True)],
)  # fmt: skip
def test_a_stage_1_directory_takes_another_host_of_the_same_gpu_only(tmp_path, change, refused):
    """A live CUDA invocation of an RTX 4090 on another host (its UUID and driver are not in the
    platform) is continued; one differing in a compared field, or with a null one, is refused
    (`common.check_unmixed`, `runtime.device.platform_differences`)."""
    platform = {"torch": torch.__version__, "device_type": "cuda", "gpu": STAGE1_GPU}
    live = {"argv": [], "version": "0", "started": "t", "code_fingerprint": "f",
            "platform": {**platform, "gpu": {**STAGE1_GPU, **change}}}  # fmt: skip
    if refused:
        with pytest.raises(ValueError, match="on another platform"):
            common.check_unmixed({"flops": [live]}, "flops", "f", platform)
    else:
        common.check_unmixed({"flops": [live]}, "flops", "f", platform)


def test_on_cuda_the_settle_waits_on_utilization_alone_and_records_processes_and_load():
    """The GPU's utilization at or below 5%, read every poll, for at most the settle minutes;
    the compute processes and the host's load average are recorded, never waited on (NVML says
    nothing of PID namespaces: in a container the list is not reliable), and a failed read of
    the processes keeps the utilization. A utilization NVML cannot read is not settled, with
    the reason. Before, a compute process listed kept the wait going (60 s here, not 30), and a
    reading without `unread` was all there was."""
    readings = iter([
        {"gpu_percent": 90, "compute_processes": 1, "unread": {}, "reason": None},
        {"gpu_percent": 3, "compute_processes": 1, "unread": {}, "reason": None},
        {"gpu_percent": 3, "compute_processes": 0, "unread": {}, "reason": None},
    ])  # fmt: skip
    now, slept = [0.0], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    found = common.settle_gpu(5, 15, lambda: next(readings), load=lambda: 7.5, sleep=sleep,
                              clock=lambda: now[0], poll=30)  # fmt: skip
    assert found["settled"] and found["waited_seconds"] == 30 and slept == [30]
    assert found["compute_processes_at_start"] == 1 and found["compute_processes_reason"] is None
    assert found["load_at_start"] == 7.5 and found["utilization_at_start"] == 3
    assert set(found) == schema.GPU_SETTLE
    no_list = {
        "gpu_percent": 2,
        "compute_processes": None,
        "reason": None,
        "unread": {"compute_processes": "NVMLError_NotSupported: Not Supported"},
    }
    kept = common.settle_gpu(5, 1, lambda: no_list, load=lambda: 0.1, sleep=sleep,
                             clock=lambda: 0.0)  # fmt: skip
    assert kept["settled"] and kept["utilization_at_start"] == 2 and kept["reason"] is None
    assert kept["compute_processes_reason"] == "NVMLError_NotSupported: Not Supported"
    busy = {"gpu_percent": 50, "compute_processes": 0, "unread": {}, "reason": None}
    now[0] = 0.0
    late = common.settle_gpu(5, 1, lambda: busy, load=lambda: 0.1, sleep=sleep,
                             clock=lambda: now[0], poll=30)  # fmt: skip
    assert not late["settled"] and late["waited_seconds"] == 60
    unread = {"gpu_percent": None, "compute_processes": None, "unread": {}, "reason": "no NVML"}
    failed = common.settle_gpu(5, 1, lambda: unread, load=lambda: 0.1, sleep=sleep,
                               clock=lambda: 0.0)  # fmt: skip
    assert not failed["settled"] and failed["reason"] == "no NVML"
    no_utilization = {
        "gpu_percent": None,
        "compute_processes": 0,
        "reason": None,
        "unread": {"gpu_percent": "NVMLError_Unknown: Unknown Error"},
    }
    blind = common.settle_gpu(5, 1, lambda: no_utilization, load=lambda: 0.1, sleep=sleep,
                              clock=lambda: 0.0)  # fmt: skip
    assert not blind["settled"] and blind["reason"] == "NVMLError_Unknown: Unknown Error"


def test_the_cuda_requirements_install_torch_from_pypi_alone():
    """torch==2.15.0 from PyPI, whose Linux wheel is the CUDA 13.2 build (its requires_dist pins
    cuda-toolkit 13.2.2): no other index, no local version such as +cu132; before, the file
    named PyTorch's cu132 index and torch==2.15.0+cu132."""
    root = Path(__file__).resolve().parents[1]
    lines = [line.split("#")[0].strip() for line in
             (root / "requirements-cuda.txt").read_text().splitlines()]  # fmt: skip
    requirements = [line for line in lines if line]
    assert "torch==2.15.0" in requirements
    assert not [line for line in requirements if line.startswith("-") or "+cu" in line]
    assert any(line.startswith("cuda-toolkit[") and line.endswith("==13.2.2") for line in lines)
