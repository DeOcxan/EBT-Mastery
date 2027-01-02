"""The timings in a stated thermal steady state (owner, 2026-12-02; docs/method.md section 26.10):
the steady state of a setting (`tools.measurement.steady_state`, Georges et al. 2007, section 4.2),
M1's heat soak (`tools/v11_budget/heat_soak.py`), their records with NVML's thermal readings
(`tools.v11_budget.machine.thermal`; null with the reason on the CPU) and their schema, and
compare-m1's columns."""

import argparse
import itertools
import json
from pathlib import Path

import pytest

from tools import measurement
from tools.v11_budget import heat_soak, latency, schema
from tools.v11_budget import measure as measure_module
from tools.v11_budget.__main__ import main
from tools.v11_budget.__main__ import parse as v11_main_parse
from tools.v11_budget.common import read_lines

TINY = ["--sizes", "8x1", "--head-width", "4"]
NO_WAIT = ["--settle-minutes", "0"]
SOAK = ["--soak-window-seconds", "0.05", "--soak-minimum-windows", "2",
        "--soak-maximum-windows", "3"]  # fmt: skip


def measure(out: Path, *extra: str) -> int:
    return main(["measure", str(out), *TINY, "--context", "8", "--comparison-sizes",
                 "--micro-batches", "2", "--steps", "2", "--device", "cpu", "--repeats", "2",
                 *NO_WAIT, *SOAK, *extra])  # fmt: skip


# The steady state of a setting


def times(values):
    """An iteration that returns the next of `values`, counting its calls."""
    values = list(values)
    calls = []

    def iteration():
        calls.append(1)
        return values[len(calls) - 1]

    return iteration, calls


def test_the_steady_state_ends_when_the_cov_of_the_last_10_falls_below_0_02():
    """Three slow first iterations, then times within ±1%: the CoV of the last 10 falls below
    0.02 first at the 13th iteration, the first window without a slow one."""
    steady = [1.0 + 0.01 * (-1) ** i for i in range(30)]
    iteration, calls = times([3.0, 2.0, 1.5, *steady])
    record = measurement.steady_state(iteration)
    assert len(calls) == record["iterations"] == 13
    assert record["steady"] and record["cov"] < 0.02
    last = record["seconds"][-10:]
    assert record["cov"] == pytest.approx(measurement.coefficient_of_variation(last))
    assert (record["window"], record["threshold"], record["limit"]) == (10, 0.02, 30)
    iteration, _ = times([1.0] * 30)
    assert measurement.steady_state(iteration)["iterations"] == 10  # never before k iterations


def test_a_setting_never_steady_is_measured_after_30_iterations_and_recorded_as_not_steady():
    iteration, calls = times([1.0, 1.5] * 20)  # CoV about 0.21 throughout
    record = measurement.steady_state(iteration)
    assert len(calls) == record["iterations"] == 30 and len(record["seconds"]) == 30
    assert not record["steady"] and record["cov"] > 0.02
    for window, limit, threshold in ((1, 30, 0.02), (10, 9, 0.02), (10, 30, 0.0)):
        with pytest.raises(ValueError):
            measurement.steady_state(iteration, window, threshold, limit)


def test_m1_and_latency_share_the_one_steady_state_with_its_defaults():
    from tools.v11_budget import latency, step

    assert step.steady_state is latency.steady_state is measurement.steady_state
    for argv in (["measure", "out"], ["latency", "out"]):
        args = v11_main_parse(argv)
        assert (args.steady_window, args.steady_threshold, args.steady_limit) == (10, 0.02, 30)
    assert not hasattr(v11_main_parse(["latency", "out"]), "warmup")  # replaced by the steady state


# M1's heat soak


def gpu_reading(degrees):
    """NVML's thermal reading of a GPU at `degrees` °C (`nvml.thermal`)."""
    return {"temperature_celsius": degrees, "sm_clock_mhz": 2520, "clocks_event_reasons": [],
            "thermal_slowdown": False, "throttled": False, "unread": {},
            "reason": None}  # fmt: skip


class Clock:
    """A clock that each step advances by its time."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def soak_with(step_times, minimum, maximum, window=60.0, tolerance=0.01):
    clock = Clock()
    pending = list(step_times)

    def step():
        seconds = pending.pop(0) if len(pending) > 1 else pending[0]
        clock.now += seconds
        return seconds

    degrees = iter(range(40, 140))
    return heat_soak.soak_windows(
        step, window, minimum, maximum, tolerance, clock=clock,
        thermal=lambda: gpu_reading(min(next(degrees), 70)),
    )  # fmt: skip


def test_the_heat_soak_runs_at_least_its_minimum_then_until_two_windows_agree_within_1_percent():
    # 30 s steps: two steps per 60 s window; slower each minute until the 12th window, then flat
    record = soak_with([30.0 + i for i in range(22)] + [52.0], minimum=10, maximum=30)
    medians = [w["median_seconds"] for w in record["windows"]]
    assert len(medians) >= 10 and record["plateau"]
    assert abs(medians[-1] / medians[-2] - 1) < 0.01
    assert all(abs(b / a - 1) >= 0.01 for a, b in itertools.pairwise(medians[:-1]))
    assert [w["window"] for w in record["windows"]] == list(range(1, len(medians) + 1))
    assert record["windows"][0]["gpu_thermal"]["temperature_celsius"] == 40
    assert record["windows"][-1]["gpu_thermal"]["temperature_celsius"] > 40
    flat = soak_with([30.0], minimum=10, maximum=30)
    assert len(flat["windows"]) == 10 and flat["plateau"]  # flat at once: still 10 min


def test_the_heat_soak_stops_at_its_maximum_and_records_no_plateau():
    record = soak_with([30.0 + 2 * i for i in range(200)], minimum=10, maximum=30)
    assert len(record["windows"]) == 30 and not record["plateau"]
    assert heat_soak.plateau([1.0, 1.0], 1, 0.01) and not heat_soak.plateau([1.0], 1, 0.01)


def test_the_heat_soak_conventions_are_10_to_30_one_minute_windows_and_1_percent():
    args = v11_main_parse(["measure", "out"])
    assert (args.soak_window_seconds, args.soak_minimum_windows, args.soak_maximum_windows,
            args.soak_tolerance) == (60.0, 10, 30, 0.01)  # fmt: skip


def test_the_heat_soak_tries_the_grid_largest_first():
    args = v11_main_parse(["measure", "out"])
    order = heat_soak.candidates(measure_module.grid(args), args.context)
    assert len(order) == 64 and {f["seq"] for f in order} == {256}  # no comparison context
    assert order[0] == {"dim": 512, "depth": 8, "seq": 256, "batch": 64, "model": "ebt",
                        "steps": 4}  # fmt: skip
    assert order[3] == {"dim": 512, "depth": 8, "seq": 256, "batch": 64,
                        "model": "autoregressive", "steps": 0}  # fmt: skip


FAKE_SOAK = """
import json, sys
args = dict(a[2:].split("=", 1) for a in sys.argv[1:])
if args["model"] == "ebt":
    sys.stderr.write("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 9 GiB\\n")
    sys.exit(1)
windows = int(args["maximum-windows"])
print(json.dumps({"windows": [{"window": i + 1, "steps": 3, "median_seconds": 0.5,
                               "gpu_thermal": {"temperature_celsius": 60}}
                              for i in range(windows)],
                  "plateau": windows > 1, "seconds": 60.0 * windows}))
"""


def soak_arguments(out: Path, dry: bool) -> argparse.Namespace:
    return argparse.Namespace(
        output=out, dry_run=dry, soak_window_seconds=60.0, soak_minimum_windows=10,
        soak_maximum_windows=30, soak_tolerance=0.01, device="cpu", vocabulary=27,
        head_width=4, context=8,
    )  # fmt: skip


def test_the_heat_soak_takes_the_next_setting_when_one_runs_out_of_memory_and_a_dry_run_one_window(
    tmp_path, monkeypatch
):
    (tmp_path / "fake_soak.py").write_text(FAKE_SOAK)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(heat_soak, "CHILD", "fake_soak")
    grid = [{"dim": 8, "depth": 1, "seq": 8, "batch": 2, "model": model, "steps": steps,
             "evaluate": 1} for model, steps in (("autoregressive", 0), ("ebt", 2))]  # fmt: skip
    out = tmp_path / "out"
    out.mkdir()
    env = measurement.child_environment()
    record = heat_soak.soak(soak_arguments(out, False), env, grid)
    assert record["setting"] == "8x1 S8 B2 autoregressive"
    assert record["not_fitting"] == [{"setting": "8x1 S8 B2 ebt k2", "reason": "out of memory"}]
    assert (record["minimum_windows"], record["maximum_windows"], record["dry"]) == (10, 30, False)
    assert set(record) == schema.HEAT_SOAK and len(record["windows"]) == 30
    assert not read_lines(out / "oom.jsonl")  # a soak's out of memory is no M1 result
    dry = heat_soak.soak(soak_arguments(out, True), env, grid)
    assert (dry["minimum_windows"], dry["maximum_windows"], dry["dry"]) == (1, 1, True)
    assert len(dry["windows"]) == 1
    assert "heat soak start 8x1 S8 B2 ebt k2" in (out / "timing.log").read_text()


def test_m1_runs_the_heat_soak_after_the_wait_before_its_first_setting_only(tmp_path):
    out = tmp_path / "stage1"
    assert measure(out) == 0
    first = json.loads((out / "command.json").read_text())["measure"][0]
    soak = first["heat_soak"]
    assert soak["setting"] == "8x1 S8 B2 ebt k2" and soak["not_fitting"] == []
    assert 2 <= len(soak["windows"]) <= 3 and not soak["dry"]
    assert all(set(w) == {"window", "steps", "median_seconds", "gpu_thermal"}
               for w in soak["windows"])  # fmt: skip
    assert soak["windows"][0]["gpu_thermal"]["reason"] == "read on CUDA only, not on cpu"
    log = (out / "timing.log").read_text().splitlines()
    assert "heat soak start" in log[0] and "heat soak done" in log[1] and " start 8x1" in log[2]
    assert schema.problems(out) == []
    assert measure(out) == 0  # nothing left to measure: no soak
    assert "heat_soak" not in json.loads((out / "command.json").read_text())["measure"][1]
    dry = tmp_path / "dry"
    assert measure(dry, "--dry-run") == 0
    soak = json.loads((dry / "command.json").read_text())["measure"][0]["heat_soak"]
    assert soak["dry"] and len(soak["windows"]) == 1


# The records


def test_every_m1_setting_records_its_steady_state_and_its_thermal_levels(tmp_path):
    out = tmp_path / "stage1"
    assert measure(out) == 0
    for record in read_lines(out / "hardware.jsonl"):
        steady = record["steady_state"]
        assert 10 <= steady["iterations"] <= 30 == steady["limit"]
        assert steady["steady"] == (steady["cov"] < 0.02)
        assert len(steady["seconds"]) == steady["iterations"]
        assert len(record["forward_backward"]["seconds"]) == 2  # the timed steps follow
        levels = record["conditions"]["gpu_thermal"]
        assert set(levels) == {"start", "end"}
        assert all(set(levels[e]) == schema.GPU_READING for e in levels)
        assert levels["start"]["temperature_celsius"] is None  # the CPU: null with the reason
        assert record["evaluation_warmup"] == 2
    assert schema.problems(out) == []
    lines = (out / "hardware.jsonl").read_text().splitlines()
    changed = json.loads(lines[0])
    changed["conditions"]["thermal_pressure"] = changed["conditions"].pop("gpu_thermal")
    (out / "hardware.jsonl").write_text(json.dumps(changed) + "\n")
    assert schema.problems(out) == [
        f"{out / 'hardware.jsonl'}:1: a steady state or thermal level of other fields"
    ]


def test_every_m6_timing_and_m7_batch_records_its_steady_state_and_its_thermal_levels(tmp_path):
    out = tmp_path / "stage1"
    assert main(["latency", str(out), *TINY, "--device", "cpu", "--batches", "1", "2",
                 "--timings", "1", "--repeats", "2", "--characters", "2", "--knobs", "1",
                 "--lengths", "2", "--generation-repeats", "2", *NO_WAIT]) == 0  # fmt: skip
    for record in read_lines(out / "latency.jsonl"):
        for kind in ("time_to_first_character", "throughput"):
            assert 10 <= record["steady_state"][kind]["iterations"] <= 30
            assert record[kind]["warmup"] == latency.WARMUP == 1 and record[kind]["repeats"] == 2
            assert set(record[kind]["conditions"]["gpu_thermal"]) == {"start", "end"}
    for record in read_lines(out / "generation.jsonl"):
        assert set(record["steady_state"]) == set(record["conditions"]) == {"1", "2"}
        assert all("gpu_thermal" in c for c in record["conditions"].values())
    assert schema.problems(out) == []


def test_a_heat_soak_record_is_refused_outside_measure_or_with_other_fields(tmp_path):
    out = tmp_path / "stage1"
    out.mkdir()
    base = {"argv": [], "version": "0", "started": "t", "code_fingerprint": "f"}
    soak = {name: None for name in schema.HEAT_SOAK}
    path = out / "command.json"
    path.write_text(json.dumps({"measure": [{**base, "heat_soak": soak}]}))
    assert schema.problems(out) == []
    for commands in ({"latency": [{**base, "heat_soak": soak}]},
                     {"measure": [{**base, "heat_soak": {**soak, "extra": 1}}]}):  # fmt: skip
        path.write_text(json.dumps(commands))
        assert schema.problems(out) == [
            f"{path}: an invocation of {next(iter(commands))} has other fields"]  # fmt: skip


def test_compare_m1_prints_each_runs_thermal_levels_and_steady_flags(tmp_path, capsys):
    def run(name, levels, steady):
        directory = tmp_path / name
        directory.mkdir()
        thermal = {edge: gpu_reading(level) for edge, level in zip(("start", "end"), levels,
                                                                  strict=True)}  # fmt: skip
        (directory / "hardware.jsonl").write_text(json.dumps({
            "key": "s1", "forward_backward": {"median": 1.0},
            "steady_state": {"steady": steady},
            "conditions": {"load_average": [1.0, 0, 0], "gpu_thermal": thermal},
        }) + "\n")  # fmt: skip
        return directory

    first, second = run("a", (50, 61), True), run("b", (72, None), False)
    assert main(["compare-m1", str(first), str(second)]) == 0
    printed = capsys.readouterr().out
    assert "| A thermal | B thermal | A SM clock | B SM clock | A steady | B steady |" in printed
    assert (
        "| s1 | 1.0000 | 1.0000 | 1.000 | 1.00 | 1.00 | 50→61 °C | 72→? °C | 2520→2520 MHz "
        "| 2520→2520 MHz | yes | no | yes |" in printed
    )


def test_the_heat_soak_requires_its_thermal_reader_and_writes_the_one_thermal_key():
    """`soak_windows` takes the device's thermal reader as a required argument, so a soak never
    records another device's state by default; its windows carry `machine.THERMAL_KEY`, the one
    key (the function `machine.thermal_key`, whose argument went unused, is gone). Before, the
    reader defaulted to the CPU's and the key was an argument."""
    from tools.v11_budget import machine

    ticks = itertools.count(0.0, 61.0)  # each read of the clock a window later

    def clock():
        return next(ticks)

    with pytest.raises(TypeError, match="thermal"):
        heat_soak.soak_windows(lambda: 1.0, 60.0, 1, 1, 0.01, clock=clock)
    record = heat_soak.soak_windows(lambda: 1.0, 60.0, 1, 1, 0.01, clock=clock,
                                    thermal=lambda: gpu_reading(50))  # fmt: skip
    assert set(record["windows"][0]) == {"window", "steps", "median_seconds", machine.THERMAL_KEY}
    assert not hasattr(machine, "thermal_key")
