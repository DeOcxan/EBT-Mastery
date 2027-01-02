"""Energy per character, item 23 (owner, 2026-12-02; docs/method.md section 26.11): the energy check
before M1 (`tools/v11_budget/energy_check.py`) on the GPU's energy counter (`tools/energy.py`).
v1.1 is measured on CUDA only (owner, 2026-12-31); here the check runs on the CPU with a fake
counter, and its CUDA parts are tested in `tests/test_cuda_platform.py`."""

import argparse
import json
import time

import pytest

from tools import energy
from tools.v11_budget import energy_check, schema
from tools.v11_budget.__main__ import VERDICT_FAILED, main
from tools.v11_budget.measure import dry_grid


def gpu_interval(seconds, gpu_mj, reason=None):
    return {"seconds": seconds, "gpu": {"gpu_mj": gpu_mj, "reason": reason}}


def test_a_phases_gpu_power_is_its_energy_in_mj_over_its_seconds_in_mw():
    """mJ per second is mW, with no factor: two 30-s intervals of 150 J each are 5 W; a phase
    with an interval whose energy was not read has no power. Before 2026-12-03 the figures were
    1000 times too large."""
    read = [gpu_interval(30.0, 150_000) for _ in range(2)]
    assert energy_check.phase_gpu(read)["gpu_mw"] == pytest.approx(5_000)
    unread = gpu_interval(30.0, None, reason="GPU energy unavailable")
    assert energy_check.phase_gpu([*read, unread]) == {"gpu_mw": None}
    assert energy_check.phase_gpu([]) == {"gpu_mw": None}


def test_the_checks_are_the_gpus_load_above_idle_and_the_counter_against_power():
    phases = {"idle_before": {"gpu_mw": 20.0}, "load": {"gpu_mw": 300_000.0},
              "idle_after": {"gpu_mw": 25.0}}  # fmt: skip
    counter = energy.counter_check([(i / 10, 300_000) for i in range(601)],
                                   {"gpu_mj": 300_000 * 60, "reason": None})  # fmt: skip
    found = energy_check.checks(phases, counter)
    assert set(found) == {"load_above_idle", "counter_consistent"}
    assert found["load_above_idle"]["passed"] and found["load_above_idle"]["gpu_idle_mw"] == 22.5
    assert found["counter_consistent"]["passed"] and energy_check.verdict(found) == "passed"
    assert not energy_check.checks(phases, None)["counter_consistent"]["passed"]
    idle = {**phases, "load": {"gpu_mw": 21.0}}
    assert not energy_check.checks(idle, counter)["load_above_idle"]["passed"]
    missing = {**phases, "load": {"gpu_mw": None}}
    assert energy_check.checks(missing, counter)["load_above_idle"]["reason"]


class FakeGpu:
    """A GPU energy counter at a constant 10 W in every phase: 10 mJ per ms of each window."""

    reason = None

    def __init__(self, index=0):
        pass

    def begin(self):
        return time.monotonic()

    def end(self, start):
        return {"gpu_mj": round(10_000 * (time.monotonic() - start)), "reason": None}


def tiny_energy_check(monkeypatch, out, fake_gpu: bool = True) -> list[str]:
    """The argv of an energy check on the CPU into `out`: phases of a fraction of a second, a
    tiny grid's heat-soak workload, and, with `fake_gpu`, a fake counter of the same power in
    every phase in place of the CPU's null reader."""
    original = energy_check.measure_arguments

    def tiny(args):
        grid = original(args)
        grid.sizes, grid.context, grid.comparison_sizes = ["8x1"], 8, []
        grid.micro_batches, grid.steps, grid.head_width, grid.device = [2], [2], 4, "cpu"
        dry_grid(grid)
        return grid

    monkeypatch.setattr(energy_check, "measure_arguments", tiny)
    if fake_gpu:
        monkeypatch.setattr(energy_check, "gpu_reader", lambda device: FakeGpu())
    return ["energy-check", str(out), "--device", "cpu", "--idle-seconds", "0.3",
            "--load-seconds", "0.3", "--interval-seconds", "0.1",
            "--settle-minutes", "0"]  # fmt: skip


def test_the_energy_check_records_idle_load_and_idle_and_writes_its_record_once(
    tmp_path, monkeypatch, capsys
):
    """On the CPU (`tiny_energy_check`): the record, its phases and checks, written once. The
    fake counter's power is the same in every phase, and on the CPU the counter is not checked
    against the power: the verdict is "failed" and the command exits 4
    (`__main__.VERDICT_FAILED`), its record kept."""
    out = tmp_path / "stage1"
    argv = tiny_energy_check(monkeypatch, out)
    assert main(argv) == VERDICT_FAILED
    record = json.loads((out / "energy_check.json").read_text())
    assert set(record) == schema.DOCUMENTS["energy_check.json"]
    assert [p for p in energy_check.PHASES if any(i["phase"] == p for i in record["intervals"])] \
        == list(energy_check.PHASES)  # fmt: skip
    assert record["workload"]["setting"] == "8x1 S8 B2 ebt k2"
    assert any("heat soak start" in line for line in record["workload_log"])
    assert not (out / "timing.log").exists()  # the workload's logs stay out of M1's
    first = record["intervals"][0]
    assert set(first["gpu_thermal"]) == schema.GPU_READING and first["gpu"]["gpu_mj"] > 0
    assert set(record["checks"]) == {"load_above_idle", "counter_consistent"}
    (invocation,) = json.loads((out / "command.json").read_text())["energy-check"]
    assert set(invocation["settle"]) == schema.SETTLE
    assert schema.problems(out) == []
    printed = capsys.readouterr().out
    assert "energy-check load_above_idle:" in printed
    assert "energy-check counter_consistent: FAILED (the counter was not checked)" in printed
    assert record["verdict"] == "failed"
    assert main(argv) == VERDICT_FAILED  # written once: a second run leaves it
    assert "exists; nothing to do" in capsys.readouterr().out


@pytest.mark.parametrize(("passed", "code", "shown"), [
    (True, 0, "passed"), (False, VERDICT_FAILED, "failed"),
])  # fmt: skip
def test_a_failed_verdict_exits_4_with_its_record_kept_and_a_passed_one_0(
    tmp_path, monkeypatch, capsys, passed, code, shown
):
    """The checks replaced by one that passes or fails: the command prints the verdict and exits
    4 when it is "failed", 0 when it is "passed"; the record is written in both, and a second run
    reports the same verdict with the same exit."""
    assert VERDICT_FAILED == 4  # beside 3, stopped at a resumable point, and 1, an error
    out = tmp_path / "stage1"
    argv = tiny_energy_check(monkeypatch, out)
    monkeypatch.setattr(
        energy_check, "checks", lambda phases, counter: {"one": {"passed": passed, "reason": None}}
    )
    assert main(argv) == code
    record = json.loads((out / "energy_check.json").read_text())
    assert record["verdict"] == shown
    assert f"energy-check verdict: {shown}" in capsys.readouterr().out
    assert main(argv) == code
    assert f"energy-check verdict: {shown}" in capsys.readouterr().out


def test_an_energy_check_on_the_cpu_never_reads_a_gpus_counter(tmp_path, monkeypatch):
    """`--device cpu` reads no GPU: every window's energy is null with the reason (`NoGpuEnergy`,
    as `machine.thermal` reads the CPU), neither the energy reader nor the counter poll opens
    NVML, and the record has no counter check. Before, the CPU run built `GpuEnergy` of CUDA
    device 0, so on a machine with a GPU it recorded GPU 0's counter."""

    def refused(*args, **kwargs):
        raise AssertionError("the CPU run opened a GPU's energy counter")

    monkeypatch.setattr(energy_check, "GpuEnergy", refused)
    monkeypatch.setattr(energy_check, "power_reader", refused)
    out = tmp_path / "stage1"
    assert main(tiny_energy_check(monkeypatch, out, fake_gpu=False)) == VERDICT_FAILED
    record = json.loads((out / "energy_check.json").read_text())
    reason = "read on CUDA only, not on cpu"
    assert record["gpu_reason"] == reason
    assert {json.dumps(i["gpu"]) for i in record["intervals"]} == {
        json.dumps({"gpu_mj": None, "reason": reason})}  # fmt: skip
    assert record["checks"]["load_above_idle"] == {"passed": False,
                                                   "reason": "a phase lacks GPU power"}  # fmt: skip
    assert record["counter_check"] is None


class SlowGpu:
    """A GPU whose counter takes 2 s of `clock` to start a window, as a slow NVML read would."""

    def __init__(self, clock):
        self.clock = clock

    def begin(self):
        self.clock.now += 2.0

    def end(self, window):
        return {"gpu_mj": 0, "reason": None}


class FakeClock:
    """A clock that only a sleep and the fake readers advance."""

    now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_each_interval_lasts_the_interval_and_each_phase_its_seconds_though_reading_takes_time():
    """Every interval is measured from its own start, so the 3 s that `close` spends here on the
    next window (2 s) and the thermal reading (1 s) do not lengthen it. Before, the sleep was
    computed from a second clock reading taken just after the first, so it was always the whole
    interval and the intervals lasted 32 and then 33 s. Each 300-s phase has 10 intervals, also
    when time passes between two phases (5 s here, as at the end of the load): it counts in the
    next phase's first interval."""
    clock = FakeClock()

    def thermal():
        clock.now += 1.0

    recorder = energy_check.Recorder(30.0, SlowGpu(clock), thermal, clock, clock.sleep)
    for name in ("idle_before", "idle_after"):
        recorder.phase(name, energy_check.until(recorder.start + 300.0, clock))
        clock.now += 5.0
    assert [i["seconds"] for i in recorder.intervals] == pytest.approx([30.0] * 20)
    assert [i["phase"] for i in recorder.intervals] == ["idle_before"] * 10 + ["idle_after"] * 10


def test_the_energy_check_dry_run_takes_30_s_per_phase_and_is_refused_under_results(
    tmp_path, monkeypatch
):
    from tools.v11_budget import common

    monkeypatch.setattr(common, "RESULTS", tmp_path / "results")
    with pytest.raises(ValueError, match="a dry run writes into a scratch directory"):
        main(["energy-check", str(tmp_path / "results" / "x"), "--dry-run"])
    assert energy_check.DRY_SECONDS == 30.0
    args = argparse.Namespace(output=tmp_path, device="cuda", dry_run=True)
    grid = energy_check.measure_arguments(args)
    assert (grid.soak_minimum_windows, grid.soak_maximum_windows, grid.sizes) == (1, 1, ["128x4"])
    assert main(["energy-check", str(tmp_path / "late"), "--device", "cpu",
                 "--max-hours", "0.1"]) == 3  # fmt: skip


def test_the_energy_check_takes_the_cpu_and_cuda_only():
    from tools.v11_budget.__main__ import parse

    assert parse(["energy-check", "out"]).device == "cuda"
    with pytest.raises(SystemExit):
        parse(["energy-check", "out", "--device", "mps"])


def energy_record() -> dict:
    """A record of energy_check.json with every field of the current code, inner fields included,
    as a CUDA energy check writes it (its values made up)."""
    judged = {"passed": True, "reason": None}
    return {
        "device": "cuda", "phases_seconds": dict.fromkeys(energy_check.PHASES, 300.0),
        "interval_seconds": 30.0, "dry": False, "gpu_reason": None,
        "workload": dict.fromkeys(schema.HEAT_SOAK), "workload_log": [],
        "intervals": [{"index": 0, "phase": "load", "start_seconds": 0.0, "seconds": 30.0,
                       "gpu": {"gpu_mj": 150_000, "reason": None},
                       "gpu_thermal": dict.fromkeys(schema.GPU_READING)}],
        "phases": {p: {"gpu_mw": 5_000.0} for p in energy_check.PHASES},
        "checks": {"load_above_idle": {**judged, "gpu_load_mw": 2.0, "gpu_idle_mw": 1.0},
                   "counter_consistent": {**judged, "ratio": 1.0, "tolerance": 0.05}},
        "counter_check": dict.fromkeys(schema.COUNTER_CHECK), "verdict": "passed",
    }  # fmt: skip


def test_an_energy_check_can_be_discarded_once_its_record_is_moved_out(tmp_path):
    """Its own record is energy_check.json (owner, 2026-12-03); after the discard the schema
    accepts the directory, and a rerun by other code beside the discarded invocation."""
    out = tmp_path / "stage1"
    out.mkdir()
    base = {"argv": [], "version": "0", "started": "t", "code_fingerprint": "old"}
    (out / "command.json").write_text(json.dumps({"energy-check": [base]}))
    (out / "energy_check.json").write_text(json.dumps(energy_record()))
    argv = ["discard", str(out), "--subcommands", "energy-check", "--reason", "units",
            "--moved-to", "energy-check-x"]  # fmt: skip
    with pytest.raises(ValueError, match=r"move energy_check\.json"):
        main(argv)
    (out / "energy_check.json").rename(tmp_path / "energy_check.json")
    assert main(argv) == 0
    (invocation,) = json.loads((out / "command.json").read_text())["energy-check"]
    assert invocation["discarded"]["reason"] == "units"
    assert invocation["discarded"]["moved_to"] == "outside the repository, folder energy-check-x"
    assert schema.problems(out) == []
    recorded = json.loads((out / "command.json").read_text())
    recorded["energy-check"].append({**base, "code_fingerprint": "new"})
    (out / "command.json").write_text(json.dumps(recorded))
    (tmp_path / "energy_check.json").rename(out / "energy_check.json")
    assert schema.problems(out) == []


def test_an_energy_check_record_of_other_fields_is_refused(tmp_path):
    out = tmp_path / "stage1"
    out.mkdir()
    fields = energy_record()
    (out / "energy_check.json").write_text(json.dumps(fields))
    assert schema.problems(out) == []
    (out / "energy_check.json").write_text(json.dumps({**fields, "extra": 1}))
    assert len(schema.problems(out)) == 1


def changed(record: dict, path: tuple, value=None, remove: bool = False) -> dict:
    """A copy of `record` with the field at `path` set to `value`, or removed."""
    copy = json.loads(json.dumps(record))
    *parents, last = path
    inner = copy
    for name in parents:
        inner = inner[name]
    if remove:
        del inner[last]
    else:
        inner[last] = value
    return copy


@pytest.mark.parametrize(("path", "value", "remove"), [
    (("counter_check", "update_period_seconds"), 0.098, False),
    (("counter_check", "update_polls"), 1000, False),
    (("counter_check", "ratio"), None, True),
    (("intervals", 0, "gpu", "energy_mj"), 1, False),
    (("intervals", 0, "seconds"), None, True),
    (("intervals", 0, "gpu_thermal", "temperature_celsius"), None, True),
    (("checks", "counter_consistent", "update_period_seconds"), 0.1, False),
    (("checks", "load_above_idle", "gpu_idle_mw"), None, True),
    (("phases", "load", "chip_mw"), 1.0, False),
    (("phases_seconds", "load"), None, True),
    (("workload", "plateau"), None, True),
])  # fmt: skip
def test_an_energy_check_record_with_an_unknown_or_missing_inner_field_is_refused(
    tmp_path, path, value, remove
):
    """The schema reads inside energy_check.json: its counter check, checks, intervals, phases and
    workload. A record of the code before 2027-01-01, whose counter check held the update period
    (`update_period_seconds`, `update_polls`), is refused. Before, only the top-level fields were
    compared, so every record here passed."""
    out = tmp_path / "stage1"
    out.mkdir()
    (out / "energy_check.json").write_text(json.dumps(changed(energy_record(), path, value,
                                                              remove)))  # fmt: skip
    (problem,) = schema.problems(out)
    assert problem.startswith(f"{out / 'energy_check.json'}: {path[0]}")
