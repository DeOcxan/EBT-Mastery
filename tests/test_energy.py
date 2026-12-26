"""Energy per character, item 23 option 3 (owner, 2026-12-02; docs/method.md section 26.11): the
chip's energy from zeus-apple-silicon, the system's from the power telemetry's accumulators
(`tools/energy.py`), and the energy check before M1 (`tools/v11_budget/energy_check.py`)."""

import argparse
import json
import math
import time

import pytest

from tools import energy
from tools.v11_budget import energy_check, schema
from tools.v11_budget.__main__ import VERDICT_FAILED, main
from tools.v11_budget.measure import dry_grid

IOREG_TEXT = """+-o AppleSmartBattery  <class AppleSmartBattery, id 0x100000a2c>
    {
      "ExternalConnected" = Yes
      "IsCharging" = No
      "InstantAmperage" = 0
      "PowerTelemetryData" = {"AccumulatedSystemLoad"=%d,"SystemLoadAccumulatorCount"=%d,\
"SystemLoad"=10342,"SystemPowerIn"=10342,"SystemVoltageIn"=20487,"SystemCurrentIn"=504,\
"BatteryPower"=0,"AccumulatedBatteryPower"=9377565,"BatteryPowerAccumulatorCount"=357,\
"AccumulatedSystemPowerIn"=535401522,"SystemPowerInAccumulatorCount"=43129}
    }
"""
"""The output of `ioreg -rw0 -c AppleSmartBattery` as read on 2026-12-02 without elevated rights
(SystemPowerIn 10342 mW = 20.487 V × 0.504 A; SystemLoad 10342 mW; BatteryPower 0; not
charging), with the system-load accumulators as parameters."""


def reading(total: int, count: int, at: float, text: str = IOREG_TEXT) -> dict:
    return {"time": at, **energy.parse_battery(text % (total, count)), "reason": None}


def test_the_telemetry_is_read_from_ioreg_text_without_elevated_rights():
    parsed = energy.parse_battery(IOREG_TEXT % (535090402, 46097))
    assert (parsed["SystemPowerIn"], parsed["SystemVoltageIn"], parsed["SystemCurrentIn"]) == (
        10342, 20487, 504)  # fmt: skip
    watts = parsed["SystemVoltageIn"] * parsed["SystemCurrentIn"] / 1e6
    assert watts == pytest.approx(10.33, abs=0.01)
    assert (parsed["SystemLoad"], parsed["BatteryPower"]) == (10342, 0)
    assert (parsed["ExternalConnected"], parsed["IsCharging"]) == (True, False)
    assert energy.parse_battery("no battery here")["AccumulatedSystemLoad"] is None
    failed = energy.read_battery(lambda command: "")
    assert failed["reason"].startswith("no PowerTelemetryData")


def test_the_system_energy_of_a_window_is_the_accumulators_mean_load_times_its_seconds():
    """Two publications of 60 one-second samples at a mean of 10342 mW, over 120 s."""
    start = reading(535090402, 46097, 100.0)
    end = reading(535090402 + 120 * 10342, 46097 + 120, 220.0)
    record = energy.system_energy(start, end)
    assert record["samples"] == 120 and record["mean_power_mw"] == pytest.approx(10342)
    assert record["energy_mj"] == pytest.approx(10342 * 120.0)
    assert record["valid"] and record["reason"] is None
    assert record["battery"]["start"] == {"external_connected": True, "is_charging": False,
                                          "battery_power_mw": 0}  # fmt: skip
    quiet = energy.system_energy(start, reading(535090402, 46097, 130.0))
    assert quiet["energy_mj"] is None and quiet["reason"] == "no telemetry sample in the window"
    broken = energy.system_energy(start, {"time": 130.0, "reason": "ioreg not run: x"})
    assert broken["energy_mj"] is None and broken["reason"] == "ioreg not run: x"


@pytest.mark.parametrize(
    ("change", "reason"),
    [('"IsCharging" = No', '"IsCharging" = Yes'), ('"BatteryPower"=0', '"BatteryPower"=-4200'),
     ('"ExternalConnected" = Yes', '"ExternalConnected" = No'),
     ('"BatteryPowerAccumulatorCount"=357', '"BatteryPowerAccumulatorCount"=358')],
)  # fmt: skip
def test_a_window_in_which_the_battery_charged_or_discharged_is_invalid_never_used(change, reason):
    start = reading(1000, 10, 0.0)
    end = reading(1000 + 60 * 9000, 70, 60.0, IOREG_TEXT.replace(change, reason))
    record = energy.system_energy(start, end)
    assert not record["valid"] and record["reason"]
    assert record["mean_power_mw"] == pytest.approx(9000)  # recorded, marked, not used


class FakeMetrics:
    cpu_total_mj, gpu_mj, ane_mj, dram_mj, gpu_sram_mj = 3565, 31, 0, 295, None


class FakeMonitor:
    def begin_window(self, key):
        self.key = key

    def end_window(self, key):
        assert key == self.key
        return FakeMetrics()


def test_the_chip_energy_is_read_by_component_and_null_with_its_reason_when_unavailable():
    chip = energy.ChipEnergy(FakeMonitor)
    record = chip.end(chip.begin())
    assert record == {"cpu_mj": 3565, "gpu_mj": 31, "ane_mj": 0, "dram_mj": 295, "reason": None}
    assert energy.chip_total(record) == 3565 + 31 + 0 + 295

    def missing():
        raise ImportError("No module named 'zeus_apple_silicon'")

    absent = energy.ChipEnergy(missing)
    record = absent.end(absent.begin())
    assert record["cpu_mj"] is None and "zeus-apple-silicon unavailable" in record["reason"]
    assert energy.chip_total(record) is None


# The checks on synthetic series


def publications(start_total, count, mean_mw, minutes, at):
    """Telemetry readings every 30 s, a publication of 60 samples at `mean_mw` every minute."""
    found, total = [], start_total
    for half in range(2 * minutes + 1):
        if half and half % 2 == 0:
            total, count = total + 60 * mean_mw, count + 60
        found.append(reading(total, count, at + 30 * half))
    return found


def test_a_phases_system_power_counts_only_the_samples_published_inside_it():
    """The phase's start reading `before`; the first reading inside it shows a publication
    measured partly before the phase (20 W); the five publications after it, at 10 W, count."""
    before = reading(0, 0, 0.0)
    inside = publications(60 * 20_000, 60, 10_000, 5, 0.0)
    phase = energy_check.phase_system([before, *inside[1:]])
    assert phase["mean_power_mw"] == pytest.approx(10_000) and phase["samples"] == 5 * 60
    assert energy_check.phase_system(inside[:2])["reason"] == "no publication inside the phase"


def chip_interval(seconds, cpu_mj, gpu_mj, ane_mj=0, dram_mj=0, reason=None):
    return {"seconds": seconds, "chip": {"cpu_mj": cpu_mj, "gpu_mj": gpu_mj, "ane_mj": ane_mj,
                                         "dram_mj": dram_mj, "reason": reason}}  # fmt: skip


def test_a_phases_chip_power_is_its_energy_in_mj_over_its_seconds_in_mw():
    """mJ per second is mW, with no factor: two 30-s intervals of 300 J on the chip (150 J on the
    GPU) each are 10 W (5 W); an interval whose chip energy was not read counts neither its
    energy nor its seconds. Before 2026-12-03 the figures were 1000 times too large."""
    read = [chip_interval(30.0, 100_000, 150_000, 0, 50_000) for _ in range(2)]
    unread = chip_interval(30.0, None, None, None, None, reason="zeus-apple-silicon unavailable")
    found = energy_check.phase_chip([*read, unread])
    assert found["chip_mw"] == pytest.approx(10_000) and found["gpu_mw"] == pytest.approx(5_000)
    assert energy_check.phase_chip([unread]) == {"chip_mw": None, "gpu_mw": None}


def phase(system_mw, chip_mw, gpu_mw):
    return {"system": {"mean_power_mw": system_mw}, "chip": {"chip_mw": chip_mw, "gpu_mw": gpu_mw}}


def interval(index, moved=None):
    return {"index": index, "battery_moved": moved}


def test_the_checks_pass_on_a_consistent_series_and_fail_each_for_its_cause():
    good = {"idle_before": phase(10_000, 2_000, 30), "load": phase(30_000, 18_000, 12_000),
            "idle_after": phase(10_300, 2_100, 35)}  # fmt: skip
    found = energy_check.checks(good, [interval(0), interval(1)])
    assert all(c["passed"] for c in found.values()), found
    assert found["system_covers_chip"]["resolution_mw"] == pytest.approx(300)
    drift = {**good, "idle_after": phase(10_600, 2_100, 35)}  # 6% apart
    assert not energy_check.checks(drift, [])["idle_agreement"]["passed"]
    idle_gpu = {**good, "load": phase(30_000, 18_000, 20)}
    assert not energy_check.checks(idle_gpu, [])["load_above_idle"]["passed"]
    short = {**good, "load": phase(20_000, 18_000, 12_000)}  # 9.85 W above idle < 15.95 − 0.3
    assert not energy_check.checks(short, [])["system_covers_chip"]["passed"]
    within = {**good, "load": phase(25_850, 18_000, 12_000)}  # 15.70 W: within the 0.3 W
    assert energy_check.checks(within, [])["system_covers_chip"]["passed"]
    charged = energy_check.checks(good, [interval(0), interval(1, "charging at the end")])
    assert charged["no_battery_window"] == {"passed": False, "intervals": [1], "reason":
                                            "the battery charged or discharged during these "
                                            "intervals"}  # fmt: skip
    empty = {**good, "idle_before": phase(None, None, None)}
    assert not any(c["passed"] for k, c in energy_check.checks(empty, []).items()
                   if k != "no_battery_window")  # fmt: skip


# The subcommand


def tiny_energy_check(monkeypatch, out) -> list[str]:
    """The argv of an energy check on the CPU into `out`: phases of a fraction of a second, a
    tiny grid's heat-soak workload, the chip read by a fake monitor and a fake telemetry
    publishing at every reading."""
    original = energy_check.measure_arguments

    def tiny(args):
        grid = original(args)
        grid.sizes, grid.context, grid.comparison_sizes = ["8x1"], 8, []
        grid.micro_batches, grid.steps, grid.head_width, grid.device = [2], [2], 4, "cpu"
        dry_grid(grid)
        return grid

    count = [0]

    def battery():
        count[0] += 1
        return reading(count[0] * 60 * 10_000, count[0] * 60, time.monotonic())

    monkeypatch.setattr(energy_check, "measure_arguments", tiny)
    monkeypatch.setattr(energy_check, "read_battery", battery)
    monkeypatch.setattr(energy_check, "ChipEnergy", lambda: energy.ChipEnergy(FakeMonitor))
    return ["energy-check", str(out), "--device", "cpu", "--idle-seconds", "0.3",
            "--load-seconds", "0.3", "--interval-seconds", "0.1",
            "--settle-minutes", "0"]  # fmt: skip


def test_the_energy_check_records_idle_load_and_idle_and_writes_its_record_once(
    tmp_path, monkeypatch, capsys
):
    """On the CPU (`tiny_energy_check`): the record, its phases and checks, written once. The
    fakes' power is the same in every phase, so nothing is above idle under load: the verdict is
    "failed" and the command exits 4 (`__main__.VERDICT_FAILED`), its record kept."""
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
    assert set(first["thermal_pressure"]) == {"level", "name", "reason"}
    assert first["system"]["mean_power_mw"] == pytest.approx(10_000)
    assert set(record["checks"]) == {"idle_agreement", "load_above_idle", "system_covers_chip",
                                     "no_battery_window"}  # fmt: skip
    (invocation,) = json.loads((out / "command.json").read_text())["energy-check"]
    assert set(invocation["settle"]) == schema.SETTLE
    assert schema.problems(out) == []
    printed = capsys.readouterr().out
    assert "energy-check idle_agreement:" in printed
    assert record["verdict"] == "failed"
    assert main(argv) == VERDICT_FAILED  # written once: a second run leaves it
    assert "exists; nothing to do" in capsys.readouterr().out


def counter_polls(power_mw: float, counter_mw: float) -> list[tuple[float, int, int]]:
    """A minute of polls every 0.1 s at `power_mw`, the counter growing at `counter_mw`."""
    return [(i / 10, int(power_mw), int(counter_mw * i / 10)) for i in range(601)]


@pytest.mark.parametrize(("counter_mw", "code", "shown"), [
    (300_000, 0, "passed"), (330_000, VERDICT_FAILED, "failed"),
])  # fmt: skip
def test_a_failed_verdict_exits_4_with_its_record_kept_and_a_passed_one_0(
    tmp_path, monkeypatch, capsys, counter_mw, code, shown
):
    """The checks replaced by a counter check of fake polls (`tools.energy.counter_check`), the
    counter 10% above the power integrated over the same span or equal to it: the command prints
    the verdict and exits 4 when it is "failed", 0 when it is "passed"; the record is written in
    both, and a second run reports the same verdict with the same exit. Before, every complete
    energy check exited 0, a failed verdict included."""
    assert VERDICT_FAILED == 4  # beside 3, stopped at a resumable point, and 1, an error
    out = tmp_path / "stage1"
    argv = tiny_energy_check(monkeypatch, out)
    counter = energy.counter_check(counter_polls(300_000, counter_mw), [])

    def checks(phases, intervals, kind, given=None):
        return {"counter_consistent": {"passed": counter["counter_consistent"], **counter}}

    monkeypatch.setattr(energy_check, "checks", checks)
    assert main(argv) == code
    record = json.loads((out / "energy_check.json").read_text())
    assert record["verdict"] == shown
    assert f"energy-check verdict: {shown}" in capsys.readouterr().out
    assert main(argv) == code
    assert f"energy-check verdict: {shown}" in capsys.readouterr().out


def test_the_energy_check_dry_run_takes_30_s_per_phase_and_is_refused_under_results(
    tmp_path, monkeypatch
):
    from tools.v11_budget import common

    monkeypatch.setattr(common, "RESULTS", tmp_path / "results")
    with pytest.raises(ValueError, match="a dry run writes into a scratch directory"):
        main(["energy-check", str(tmp_path / "results" / "x"), "--dry-run"])
    assert energy_check.DRY_SECONDS == 30.0
    args = argparse.Namespace(output=tmp_path, device="mps", dry_run=True)
    grid = energy_check.measure_arguments(args)
    assert (grid.soak_minimum_windows, grid.soak_maximum_windows, grid.sizes) == (1, 1, ["128x4"])
    assert main(["energy-check", str(tmp_path / "late"), "--max-hours", "0.1"]) == 3


def test_an_energy_check_can_be_discarded_once_its_record_is_moved_out(tmp_path):
    """Its own record is energy_check.json (owner, 2026-12-03); after the discard the schema
    accepts the directory, and a rerun by other code beside the discarded invocation."""
    out = tmp_path / "stage1"
    out.mkdir()
    base = {"argv": [], "version": "0", "started": "t", "code_fingerprint": "old"}
    (out / "command.json").write_text(json.dumps({"energy-check": [base]}))
    (out / "energy_check.json").write_text(json.dumps(
        dict.fromkeys(schema.DOCUMENTS["energy_check.json"])))  # fmt: skip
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
    fields = dict.fromkeys(schema.DOCUMENTS["energy_check.json"])
    (out / "energy_check.json").write_text(json.dumps(fields))
    assert schema.problems(out) == []
    (out / "energy_check.json").write_text(json.dumps({**fields, "extra": 1}))
    assert len(schema.problems(out)) == 1


@pytest.mark.mps
def test_a_real_one_second_window_reads_finite_numbers_from_both_sources():
    """The chip: finite CPU, GPU and DRAM energy over 1 s. The system: both readings hold finite
    accumulators and power; the telemetry is published about once a minute, so a 1-s window
    holds a sample only by chance, and then its mean power is finite, otherwise it is null with
    its reason."""
    chip = energy.ChipEnergy()
    assert chip.reason is None, chip.reason
    start, key = energy.read_battery(), chip.begin()
    time.sleep(1.0)
    record, end = chip.end(key), energy.read_battery()
    assert record["reason"] is None
    for component in ("cpu_mj", "gpu_mj", "dram_mj"):
        assert math.isfinite(record[component]) and record[component] >= 0
    for reading_ in (start, end):
        assert reading_["reason"] is None, reading_["reason"]
        for field in ("AccumulatedSystemLoad", "SystemLoadAccumulatorCount", "SystemLoad"):
            assert math.isfinite(reading_[field])
    system = energy.system_energy(start, end)
    assert system["seconds"] == pytest.approx(1.0, abs=0.5)
    if system["samples"]:
        assert math.isfinite(system["mean_power_mw"]) and system["mean_power_mw"] > 0
    else:
        assert system["reason"] == "no telemetry sample in the window"
