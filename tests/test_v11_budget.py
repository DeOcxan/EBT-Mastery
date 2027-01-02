"""The Stage 1 measurements (tools/v11_budget/) on tiny settings on the CPU: each writes its
records setting by setting, records an out of memory as a result, stops at --max-hours and
resumes, and regenerates its tables byte for byte."""

import argparse
import itertools
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tools import measurement
from tools.tool_fingerprint import tool_fingerprint
from tools.v11_budget import common, flops, latency, prefixes, project, schema, step
from tools.v11_budget import measure as measure_module
from tools.v11_budget.__main__ import main
from tools.v11_budget.__main__ import parse as v11_main_parse
from tools.v11_budget.common import read_lines

TINY = ["--sizes", "8x1", "--head-width", "4"]
NO_WAIT = ["--settle-minutes", "0"]
"""The timing subcommands start at once, whatever the load (the wait is tested on its own)."""
SOAK = ["--soak-window-seconds", "0.05", "--soak-minimum-windows", "2",
        "--soak-maximum-windows", "3"]  # fmt: skip
"""M1's heat soak in windows of 50 ms, 2 or 3 of them (the soak is tested on its own)."""
FAKE_CHILD = """
import json, sys
import os
args = dict(a[2:].split("=", 1) for a in sys.argv[1:])
with open(args["log"], "a") as log:
    log.write(args["model"] + "\\n")
with open(args["log"] + ".environment", "a") as log:
    log.write(os.environ["EQUIPOISE_MEASUREMENT_PARENT"] + " " + sys.argv[0] + "\\n")
if args["model"] == "ebt":
    sys.stderr.write("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 9 GiB\\n")
    sys.exit(1)
print(json.dumps({"key": "%sx%s S%s B%s %s" % (args["dim"], args["depth"], args["seq"],
                  args["batch"], args["model"]), "seq": int(args["seq"])}))
"""


@pytest.fixture
def fake_child(tmp_path, monkeypatch):
    """A child that records each call and runs out of memory for the EBT."""
    (tmp_path / "fake_step.py").write_text(FAKE_CHILD)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(measure_module, "CHILD", "fake_step")
    calls = tmp_path / "calls.txt"
    original = measure_module.grid

    def grid(args):
        return [{**fields, "log": str(calls)} for fields in original(args)]

    monkeypatch.setattr(measure_module, "grid", grid)
    return calls


TINY_M1 = [*TINY, "--context", "8", "--comparison-sizes", "--micro-batches", "2", "--steps", "2",
           "--device", "cpu"]  # fmt: skip


def measure(out: Path, *extra: str) -> int:
    return main(["measure", str(out), *TINY_M1, *NO_WAIT, *SOAK, *extra])


def tiny_order() -> list[str]:
    """The models of the tiny grid of `measure`, in the order of the default seed
    (`common.measurement_order`)."""
    args = v11_main_parse(["measure", "out", *TINY_M1])
    settings = measure_module.grid(args)
    ordered = common.measurement_order(settings, measure_module.size_of, args.order_seed)
    return [fields["model"] for _, fields in ordered]


def test_m1_records_an_out_of_memory_as_a_result_and_skips_finished_settings(tmp_path, fake_child):
    out = tmp_path / "stage1"
    assert measure(out) == 0
    assert [r["key"] for r in read_lines(out / "hardware.jsonl")] == ["8x1 S8 B2 autoregressive"]
    (oom,) = read_lines(out / "oom.jsonl")
    assert (oom["key"], oom["reason"]) == ("8x1 S8 B2 ebt k2", "out of memory")
    assert fake_child.read_text().split() == tiny_order()
    assert measure(out) == 0  # every setting is recorded: no process runs
    assert fake_child.read_text().split() == tiny_order()
    assert set(json.loads((out / "memory.json").read_text())) == schema.DOCUMENTS["memory.json"]
    (first, _) = json.loads((out / "command.json").read_text())["measure"]
    assert first["code_fingerprint"] == tool_fingerprint("tools.v11_budget.measure")
    assert first["argv"][:2] == ["measure", str(out)] and first["version"]


class Deadline:
    """Time for one setting: a deadline whose time left is ample once, then none."""

    def __init__(self, max_hours):
        self.left = [3600.0, 0.0]

    def remaining(self):
        return self.left.pop(0) if self.left else 0.0


def test_m1_stops_at_max_hours_between_settings_and_the_same_command_resumes(
    tmp_path, fake_child, monkeypatch
):
    monkeypatch.setattr(measure_module, "Deadline", Deadline)
    out = tmp_path / "stage1"
    assert measure(out, "--max-hours", "1") == 3  # time for the first setting only
    assert fake_child.read_text().split() == tiny_order()[:1]
    assert measure(out, "--max-hours", "1") == 0  # the second setting, then complete
    assert fake_child.read_text().split() == tiny_order()


def test_m1_measures_a_real_setting_with_its_schema(tmp_path):
    out = tmp_path / "stage1"
    assert measure(out, "--repeats", "2") == 0
    records = sorted(read_lines(out / "hardware.jsonl"), key=lambda r: r["key"])
    assert [r["key"] for r in records] == ["8x1 S8 B2 autoregressive", "8x1 S8 B2 ebt k2"]
    autoregressive, ebt = records
    assert {r["family"]: r["order"]["position"] for r in records} == {
        model: position for position, model in enumerate(tiny_order())}  # fmt: skip
    assert {r["order"]["seed"] for r in records} == {common.ORDER_SEED}
    assert (autoregressive["rows"], ebt["rows"]) == (2, 3)  # 1.5 rows per fresh row, replay full
    assert all(len(r["forward_backward"]["seconds"]) == 2 for r in records)
    assert schema.problems(out) == []


def test_m5_finds_every_count_equal_and_regenerates_its_table(tmp_path):
    out = tmp_path / "stage1"
    assert main(["flops", str(out), *TINY, "--context", "8", "--steps", "2"]) == 0
    records = read_lines(out / "flops.jsonl")
    kinds = {(r["family"], r["kind"], r["replay"]) for r in records}
    assert ("ebt", "training_call", True) in kinds and ("ebt", "second_order", False) in kinds
    assert all(r["equal"] for r in records)
    rows = {r["replay"]: r["rows"] for r in records if r["kind"] == "training_call"}
    assert rows == {False: 2, True: 3}
    assert (out / "flops.md").read_text() == flops.markdown(records)
    assert torch.get_default_dtype() == torch.float32  # restored after the float64 count
    records[0] = {**records[0], "measured": records[0]["measured"] + 1, "equal": False}
    assert "| not equal |" in flops.markdown(records)


def test_m5_counts_the_d5_convention_with_k(tmp_path):
    """D.5 is 20N × k per observed token per call (design.md section 4.9, item 4, fixed
    2026-11-28; method.md 22.4): per row and character the training call at k steps costs k
    times the second-order step (k = 1), whose count gives 20N."""
    out = tmp_path / "stage1"
    assert main(["flops", str(out), *TINY, "--context", "8", "--steps", "2", "3"]) == 0
    records = [r for r in read_lines(out / "flops.jsonl") if r["paper_convention"] is not None]
    (first,) = [r for r in records if r["kind"] == "second_order" and not r["replay"]]
    per_token = first["paper_convention"] // (first["rows"] * 8)
    assert per_token * first["rows"] * 8 == first["paper_convention"] and per_token % 20 == 0
    assert {r["steps"] for r in records} == {1, 2, 3}
    for r in records:
        assert r["paper_convention"] == per_token * r["rows"] * 8 * r["steps"], r
    assert "20N × k per observed token per call" in flops.markdown(records)


def test_m6_m7_and_m1b_write_their_records_and_regenerate_the_projection(tmp_path):
    out = tmp_path / "stage1"
    assert measure(out, "--repeats", "2", "--micro-batches", "2", "4") == 0
    assert main(["latency", str(out), *TINY, "--device", "cpu", "--batches", "1", "2",
                 "--timings", "2", "--repeats", "3", "--characters", "4",
                 "--knobs", "1", "2", "--lengths", "4", "6",
                 "--generation-repeats", "2", *NO_WAIT]) == 0  # fmt: skip
    timings = read_lines(out / "latency.jsonl")
    assert len(timings) == 2 * 2 * 2 * 2  # families, knobs, batches, timings
    assert all(r["throughput"]["conditions"]["temperature"] == 1.0 for r in timings)
    generation = read_lines(out / "generation.jsonl")
    assert len(generation) == 2 * 2 * 2  # families, knobs, lengths
    assert {r["characters"] for r in generation} == {4, 6}
    assert all(set(r["seconds_per_character"]) == {"1", "2"} for r in generation)
    arguments = [
        "project",
        str(out),
        "--sizes",
        "8x1",
        "--steps",
        "2",
        "--context",
        "8",
        "--batches",
        "4",
        "8",
        "--seeds",
        "5",
        "10",
        "--c6-batches",
        "1",
        "2",
        "--c2-batch",
        "2",
        "--c3-batch",
        "1",
        "--c6-knobs",
        "1",
        "2",
        "--sample-length",
        "4",
        "--c6-characters",
        "6",
    ]
    assert main(arguments) == 0
    first = (out / "projection.md").read_bytes()
    assert main(arguments) == 0
    assert (out / "projection.md").read_bytes() == first
    result = json.loads((out / "projection.json").read_text())
    assert {c["batch"] for c in result["choices"]} == {4, 8}
    assert all(set(c["seeds"]) == {"5", "10"} for c in result["choices"])
    assert all(c["seeds"]["5"]["evaluation_hours"] is not None for c in result["choices"])
    assert schema.problems(out) == []


def test_m8_records_the_index_and_m11_the_percentile_and_coverage(tmp_path):
    out = tmp_path / "stage1"
    assert main(["span-index", str(out), "--characters", "50000"]) == 0
    assert schema.problems(out) == []
    record = json.loads((out / "span_index.json").read_text())
    assert record["index_bytes"] == 13 * (50_000 - 19) + 19  # hash, start, character per window
    rng = np.random.default_rng(0)
    words = [" ".join(rng.choice(["the", "of", "a", "text", "word"], 400)) for _ in range(30)]
    train = " ".join(words)
    reference = prefixes.distributions(train)
    whole = prefixes.measure(train, train, reference, np.random.default_rng(1))
    assert whole["divergence"] == {"words": 0.0, "char3": 0.0}
    assert whole["coverage"] == {"token_weighted": 1.0, "type_weighted": 1.0}
    part = prefixes.measure(train[:2000], train, reference, np.random.default_rng(1))
    assert len(part["slice_divergences"]["words"]) == prefixes.SLICES
    assert all(0 <= value <= 1 for value in part["percentile"].values())


def test_the_schema_check_finds_a_changed_record_and_a_second_code(tmp_path, fake_child):
    out = tmp_path / "stage1"
    assert measure(out) == 0
    (out / "hardware.jsonl").unlink()  # the fake child's records hold a key only
    assert schema.problems(out) == []
    lines = (out / "oom.jsonl").read_text().splitlines()
    (out / "oom.jsonl").write_text(json.dumps({**json.loads(lines[0]), "extra": 1}) + "\n")
    commands = json.loads((out / "command.json").read_text())
    commands["measure"].append({**commands["measure"][0], "code_fingerprint": "other"})
    (out / "command.json").write_text(json.dumps(commands))
    found = schema.problems(out)
    assert any("oom.jsonl:1: fields ['extra'] differ" in p for p in found)
    assert any("measure was run by more than one code fingerprint" in p for p in found)


def test_the_child_of_m1_is_the_step_module():
    assert measure_module.CHILD == "tools.v11_budget.step"
    assert sys.modules["tools.v11_budget.measure"] is measure_module


def test_m11_coverage_is_token_and_type_weighted():
    """The training split's words a ×3, b, c; a prefix holding only a covers 3 of its 5 tokens
    and 1 of its 3 types."""
    reference = {"a": 3, "b": 1, "c": 1}
    assert prefixes.coverage({"a": 2}, reference) == {
        "token_weighted": 3 / 5, "type_weighted": 1 / 3,
    }  # fmt: skip


def test_m1_starts_each_child_through_measured_child_with_its_parent(tmp_path, fake_child):
    """Every child of M1 (the heat soak's and each setting's) starts through
    `tools.measured_child`, which ties it to its parent before the setting's module is imported,
    and carries this process's PID as its parent. Before, the child ran the setting's module
    directly and tied itself to its parent only after its imports (torch's among them)."""
    out = tmp_path / "stage1"
    assert measure(out) == 0
    lines = Path(f"{fake_child}.environment").read_text().splitlines()
    assert [line.split()[0] for line in lines] == [str(os.getpid())] * 2
    assert all(line.split()[1].endswith("fake_step.py") for line in lines)
    started = []
    original = measurement.subprocess.Popen

    class Recorded(original):
        def __init__(self, command, **kwargs):
            started.append(command)
            super().__init__(command, **kwargs)

    other = tmp_path / "other"
    try:
        measurement.subprocess.Popen = Recorded
        assert measure(other) == 0
    finally:
        measurement.subprocess.Popen = original
    assert [c[1:3] for c in started] == [["-m", "tools.measured_child"]] * len(started)
    assert {c[3] for c in started} == {"tools.v11_budget.heat_soak", "fake_step"}


def test_m1_reads_no_macos_tool_for_its_memory_record(tmp_path, fake_child, monkeypatch):
    """memory.json comes from the one free-memory definition (`runtime.memory.free_memory`,
    NVML's on CUDA, null with the reason on the CPU): no `memory_pressure` or `sysctl` is run.
    Before, `tools.measurement.free_memory` ran `memory_pressure`, which Linux lacks: M1 stopped
    with FileNotFoundError before its first setting on the pod (2026-12-31)."""
    original = subprocess.run

    def no_macos_tools(command, *args, **kwargs):
        if command and command[0] in ("memory_pressure", "sysctl"):
            raise FileNotFoundError(2, "No such file or directory", command[0])
        return original(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", no_macos_tools)
    out = tmp_path / "stage1"
    assert measure(out) == 0
    memory = json.loads((out / "memory.json").read_text())
    assert set(memory) == schema.DOCUMENTS["memory.json"] and memory["device"] == "cpu"
    assert memory["gpu_memory"]["free_bytes"] is None
    assert memory["gpu_memory"]["reason"] == "read on CUDA only, not on cpu"


def test_m6_measures_in_a_child_started_through_measured_child(tmp_path, monkeypatch):
    """The measuring process of latency starts through `tools.measured_child`, with this
    process's PID as its parent in the environment it starts with."""
    started = []
    original = subprocess.Popen

    class Recorded(original):
        def __init__(self, command, **kwargs):
            started.append((command, kwargs["env"]))
            super().__init__(command, **kwargs)

    monkeypatch.setattr(latency.subprocess, "Popen", Recorded)
    out = tmp_path / "stage1"
    assert main(["latency", str(out), *TINY, "--device", "cpu", "--batches", "1",
                 "--timings", "1", "--repeats", "1", "--characters", "2",
                 "--knobs", "1", "--lengths", "2", "--generation-repeats", "1",
                 *NO_WAIT]) == 0  # fmt: skip
    ((command, env),) = started
    assert command[:4] == [sys.executable, "-m", "tools.measured_child", "tools.v11_budget.latency"]
    assert env["EQUIPOISE_MEASUREMENT_PARENT"] == str(os.getpid())
    assert (
        len(read_lines(out / "latency.jsonl")) == 2
        and len(read_lines(out / "generation.jsonl")) == 2
    )
    (invocation,) = json.loads((out / "command.json").read_text())["latency"]
    assert invocation["code_fingerprint"] == tool_fingerprint("tools.v11_budget.latency")


def test_m1_refuses_to_resume_a_directory_of_another_device_before_any_setting(
    tmp_path, fake_child
):
    out = tmp_path / "stage1"
    assert measure(out) == 0
    (out / "oom.jsonl").unlink()  # the EBT's setting is to be measured again
    memory = json.loads((out / "memory.json").read_text())
    (out / "memory.json").write_text(json.dumps({**memory, "device": "cuda"}))
    calls = fake_child.read_text()
    with pytest.raises(ValueError, match=r"memory\.json records a measurement on .cuda."):
        measure(out)
    assert fake_child.read_text() == calls  # no setting started
    (out / "memory.json").write_text(json.dumps(memory))
    assert measure(out) == 0 and fake_child.read_text() == calls + "ebt\n"


@pytest.mark.parametrize("hours", ["0", "-1"])
def test_no_time_exits_3_at_once_without_a_setting(tmp_path, fake_child, hours):
    out = tmp_path / "stage1"
    assert measure(out, "--max-hours", hours) == 3
    assert not fake_child.exists() and not out.exists()
    assert measure(out, "--max-hours", "0.5") == 0  # a fraction of an hour is accepted


def test_a_torn_line_is_refused_by_name(tmp_path, fake_child):
    out = tmp_path / "stage1"
    assert measure(out) == 0
    with (out / "oom.jsonl").open("a") as handle:
        handle.write('{"key": "8x1 S8')
    with pytest.raises(ValueError, match=r"oom.jsonl:2: a torn or unreadable line"):
        measure(out)


def test_no_child_outlives_an_interrupted_measurement(tmp_path, monkeypatch):
    """A KeyboardInterrupt while the child runs: its process group is killed and reaped."""
    started = []
    original = subprocess.Popen

    class Interrupted(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            started.append(self)

        def communicate(self, timeout=None):
            raise KeyboardInterrupt

    monkeypatch.setattr(measurement.subprocess, "Popen", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        measurement.run_measurement(
            tmp_path, [sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ),
            {}, 600, name="sleeping", records="x.jsonl",
        )  # fmt: skip
    (child,) = started
    assert child.poll() is not None  # killed and reaped, not left running


def test_the_cpu_allocators_message_is_an_out_of_memory():
    message = "RuntimeError: DefaultCPUAllocator: can't allocate memory: you tried to allocate"
    assert measurement.is_out_of_memory(1, message)
    assert not measurement.is_out_of_memory(1, "RuntimeError: shape mismatch")


def test_the_default_m1_grid_is_the_decided_80_settings():
    grid = measure_module.grid(v11_main_parse(["measure", "out"]))
    assert len(grid) == 80
    at_256 = [f for f in grid if f["seq"] == 256]
    assert len(at_256) == 64
    assert {(f["dim"], f["depth"]) for f in at_256} == {(128, 4), (256, 6), (384, 6), (512, 8)}
    assert {(f["dim"], f["depth"], f["seq"]) for f in grid if f["seq"] != 256} == {(256, 6, 128)}
    assert {f["batch"] for f in grid} == {8, 16, 32, 64}
    assert {(f["model"], f["steps"]) for f in grid} == {
        ("autoregressive", 0), ("ebt", 2), ("ebt", 3), ("ebt", 4),
    }  # fmt: skip


# M1b against hand cases


def hardware(family, micro, steps, fb=1.0, optimizer=0.5, flops=100, evaluation=0.8):
    """An M1 record; the evaluation timed only by the autoregressive model and the EBT at k = 4,
    as M1 times it."""
    return {"key": f"{family} {micro} {steps}", "family": family, "dim": 8, "depth": 1,
            "seq": 4, "micro_batch": micro, "steps": steps, "flops_per_micro_batch": flops,
            "forward_backward": {"median": fb}, "optimizer": {"median": optimizer},
            "evaluation": {"median": evaluation} if steps in (None, 4) else None}  # fmt: skip


def test_m1b_takes_the_ebt_micro_batch_at_which_every_k_fits():
    """At micro-batch 16 only k = 2 and 3 fit (k = 4 ran out of memory): the EBT takes 8, the
    largest at which every k fits, and averages over all three k there."""
    records = [hardware("ebt", 8, k, fb=float(k)) for k in (2, 3, 4)]
    records += [hardware("ebt", 16, k) for k in (2, 3)]
    step = project.Step(records, 4, 16, (2, 3, 4))
    assert step.micro_batch == 8
    assert step.seconds == 2 * 3.0 + 0.5  # 2 micro-batches at the mean k's time, the optimizer
    ar = [hardware("autoregressive", m, None) for m in (8, 16)]
    assert project.Step(ar, 4, 16, None).micro_batch == 16
    with pytest.raises(LookupError, match="at every k"):
        project.Step(records[3:], 4, 16, (2, 3, 4))


def test_m1b_averages_over_the_requested_k_only_and_times_the_evaluation_once():
    """M1 measured k = 2, 3 and 4 at micro-batch 8, the evaluation in the k = 4 setting alone
    (0.8 s over 8 rows). --steps 2 3 averages over k = 2 and 3 only and still takes that one
    evaluation timing; a requested k M1 did not measure is refused."""
    records = [hardware("ebt", 8, k, fb=float(k), flops=100 * k) for k in (2, 3, 4)]
    step = project.Step(records, 4, 8, (2, 3))
    assert step.seconds == 2.5 + 0.5 and step.flops == 250
    assert step.evaluation_per_window == 0.1
    assert project.Step(records, 4, 8, (4,)).seconds == 4.5
    with pytest.raises(LookupError, match="at every k of \\[2, 5\\]"):
        project.Step(records, 4, 8, (2, 5))
    with pytest.raises(LookupError, match="with its evaluation timed"):
        project.Step(records[:2], 4, 8, (2, 3))
    given = ["measure", "out", "--sizes", "8x1", "--comparison-sizes", "--micro-batches", "2"]
    grid = measure_module.grid(v11_main_parse(given))
    assert [(f["model"], f["steps"], f["evaluate"]) for f in grid] == [
        ("autoregressive", 0, 1), ("ebt", 2, 0), ("ebt", 3, 0), ("ebt", 4, 1)]  # fmt: skip


def test_m1b_prices_both_families_at_the_autoregressive_models_passes():
    """One pass of 90M characters at the autoregressive model's 100 FLOPs per micro-batch of 8
    rows of 4 characters: 90M · 100 / 32 FLOPs, the same mark for the EBT."""
    ar = project.Step([hardware("autoregressive", 8, None)], 4, 8, None)
    assert project.common_marks((1.0, 2.0), ar) == [90_000_000 * 100 / 32,
                                                    2 * 90_000_000 * 100 / 32]  # fmt: skip
    ebt = project.Step([hardware("ebt", 8, k, flops=400) for k in (2, 3, 4)], 4, 8, (2, 3, 4))
    args = v11_main_parse(["project", "out", "--context", "4"])
    marks = project.common_marks((1.0,), ar)
    windows = (10 * 1_000_000 + project.TEST_CHARACTERS + project.OOD_CHARACTERS) / 4
    expected = (marks[0] / 400 * 1.5 + windows * 0.1) / 3600
    assert ebt.run_hours(marks, 0.2, args) == pytest.approx(expected)


def test_m1b_prices_c2_c3_and_c6_at_their_batch_knob_and_length():
    """M7's seconds per character at the length 2: at knob 1, 1.0 at batch 1, 0.5 at 8, 0.25 at
    32; at knob 8 twice that, linear in the knob between. C2 at batch 32 over the knob grid; C3's
    generation at batch 8 and --c3-knob 8 (1.0), with the EBT's own score, one window per
    candidate at M1's evaluation time per window (0.8 s over 8 rows: 0.1 s); C6's throughput at
    M7's time per character at --c6-characters 2 per row, its time to first character from M6
    (0 here). A length M7 did not measure is not priced."""
    per_char = {1: {"1": 1.0, "8": 0.5, "32": 0.25}, 8: {"1": 2.0, "8": 1.0, "32": 0.5}}
    generation = [{"dim": 8, "depth": 1, "family": f, "knob": k, "characters": 2,
                   "seconds_per_character": per_char[k]}
                  for f in ("autoregressive", "ebt") for k in (1, 8)]  # fmt: skip
    latency = [{"dim": 8, "depth": 1, "family": f, "knob": k, "batch": b,
                "time_to_first_character": {"median_seconds": 0.0},
                "throughput": {"median_seconds": 0.0}}
               for f in ("autoregressive", "ebt") for k in (1, 8) for b in (1, 8, 32)]  # fmt: skip
    steps = {"ebt": project.Step([hardware("ebt", 8, k) for k in (2, 3, 4)], 4, 8, (2, 3, 4))}
    args = v11_main_parse(["project", "out", "--samples", "10", "--sample-length", "2",
                           "--temperature-evaluations", "1", "--c3-prompts", "3",
                           "--c3-candidates", "4", "--c3-batch", "8", "--c3-knob", "8",
                           "--c6-characters", "2"])  # fmt: skip
    hours = project.evaluation_hours(args, (8, 1), 1, 1, steps, latency, generation)
    at_32 = [0.25 + 0.25 * (k - 1) / 7 for k in project.KNOB_GRID]
    c2 = sum(at_32) * 10 * 2  # every knob of the grid at batch 32, 10 samples of 2 characters
    c3 = 3 * 4 * 2 * 1.0  # the candidates' generation at batch 8 and knob 8
    own = 3 * 4 * 0.1  # the EBT's own score: one window per candidate
    rows = {1: 1 * 1.0 + 8 * 0.5 + 32 * 0.25, 8: 1 * 2.0 + 8 * 1.0 + 32 * 0.5}
    c6 = project.C6_CALLS * 2 * (rows[1] + rows[8])  # 2 characters per row, every knob and batch
    assert hours * 3600 == pytest.approx(2 * (c2 + c3 + c6) + own)
    args.c3_knob = 1
    lower = project.evaluation_hours(args, (8, 1), 1, 1, steps, latency, generation)
    assert (hours - lower) * 3600 == pytest.approx(2 * 3 * 4 * 2 * (1.0 - 0.5))
    for name, value in (("c2_batch", 16), ("sample_length", 3), ("c6_characters", 3)):
        changed = argparse.Namespace(**{**vars(args), name: value})  # not measured by M7
        assert project.evaluation_hours(changed, (8, 1), 1, 1, steps, latency, generation) is None


def test_m1b_runs_both_families_to_the_same_mark_flops():
    """A choice's marks are one FLOP value each for both families, the autoregressive model's
    passes; the EBT's hours are its run to those FLOPs, not to its own passes."""
    ar = project.Step([hardware("autoregressive", 8, None)], 4, 8, None)
    ebt = project.Step([hardware("ebt", 8, k, flops=400) for k in (2, 3, 4)], 4, 8, (2, 3, 4))
    args = v11_main_parse(["project", "out", "--context", "4", "--seeds", "5"])
    choice = project.costs(args, (8, 1), 8, "passes:1", 0.2,
                           {"autoregressive": ar, "ebt": ebt}, [], [])  # fmt: skip
    assert choice["mark_flops"] == project.common_marks((1.0,), ar)
    assert choice["families"]["ebt"]["run"] == ebt.run_hours(choice["mark_flops"], 0.2, args)


def test_m1b_prices_w5_with_its_unablated_reference():
    """W5 trains, per family and run, the unablated reference beside each declared component:
    (1 + 3) × 2 runs per family at its smallest-mark hours."""
    ar = project.Step([hardware("autoregressive", 8, None)], 4, 8, None)
    ebt = project.Step([hardware("ebt", 8, k, flops=400) for k in (2, 3, 4)], 4, 8, (2, 3, 4))
    args = v11_main_parse(["project", "out", "--context", "4", "--seeds", "5",
                           "--w5-components", "3", "--w5-runs", "2"])  # fmt: skip
    choice = project.costs(args, (8, 1), 8, "passes:1", 0.2,
                           {"autoregressive": ar, "ebt": ebt}, [], [])  # fmt: skip
    smallest = [choice["families"][f]["smallest"] for f in ("autoregressive", "ebt")]
    assert choice["stages"]["w5"]["hours"] == pytest.approx((1 + 3) * 2 * sum(smallest))


ROOT = Path(__file__).resolve().parents[1]
LONG = {
    "measure": ["--context", "8", "--comparison-sizes", "--micro-batches", "2", "--steps", "2",
                "--repeats", "100000000", *NO_WAIT, "--soak-window-seconds", "3600",
                "--soak-minimum-windows", "1", "--soak-maximum-windows", "1"],
    "latency": ["--batches", "1", "--timings", "1", "--knobs", "1", "--lengths", "2",
                "--repeats", "100000000", *NO_WAIT],
}  # fmt: skip
"""Arguments under which the measured child runs far longer than the test; M1's first child is
its heat soak, of one window of an hour."""


def child_of(pid: int, seconds: float = 60) -> int:
    """The PID of the child process of `pid`, once it has one."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout
        if found.split():
            return int(found.split()[0])
        time.sleep(0.2)
    raise AssertionError(f"process {pid} started no child within {seconds} s")


def alive(pid: int) -> bool:
    """Whether the process `pid` still runs: it exists (signal 0) and is no zombie. A zombie has
    ended ("a process that has terminated execution, but has not yet been wait(2)ed for",
    kill(2)) and is reaped only when its new parent waits: by init(1), "or by the nearest
    "subreaper"" (wait(2)); in a container whose PID 1 reaps nothing it stays one, and signal 0
    still finds it. Its state is read from /proc/PID/stat on Linux (the third field, "Z" for a
    zombie, proc_pid_stat(5)) and from ps(1) elsewhere."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if sys.platform == "linux" and stat.exists():
        try:
            state = stat.read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, IndexError):
            return False
        return state != "Z"
    found = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(found.stdout.strip()) and not found.stdout.strip().startswith("Z")


@pytest.mark.parametrize(
    ("subcommand", "signum"),
    [("measure", signal.SIGTERM), ("measure", signal.SIGHUP), ("measure", signal.SIGKILL),
     ("latency", signal.SIGTERM), ("latency", signal.SIGKILL)],
)  # fmt: skip
def test_no_measured_child_outlives_its_parent_ended_by_a_signal(tmp_path, subcommand, signum):
    """Real processes on the CPU, the parent signalled as soon as its child exists, while the
    child is still importing: the parent's SIGTERM or SIGHUP (closing the Terminal window)
    becomes SystemExit (exit 128 + the signal), whose `finally` kills the child's group; after a
    SIGKILL, which no handler sees, the child finds its parent gone and ends itself. Either way
    no child remains after a few seconds."""
    parent = subprocess.Popen(
        [sys.executable, "-m", "tools.v11_budget", subcommand, str(tmp_path / "stage1"), *TINY,
         "--device", "cpu", *LONG[subcommand]],
        cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        child = child_of(parent.pid)
        parent.send_signal(signum)
        code = parent.wait(timeout=30)
        assert code == (-signum if signum == signal.SIGKILL else 128 + signum)
        deadline = time.monotonic() + 10
        while alive(child) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not alive(child), f"the child {child} outlived its parent"
    finally:
        if parent.poll() is None:
            parent.kill()


SLOW_IMPORT = """
import time
time.sleep(600)  # a module still importing, as torch from a slow volume
"""
SPAWNER = """
import subprocess, sys
from tools import measured_child
from tools.measurement import child_environment
child = subprocess.Popen(measured_child.command("slow_import"), env=child_environment())
print(child.pid, flush=True)
child.wait()
"""


def test_a_child_still_importing_ends_when_its_parent_is_killed(tmp_path):
    """The parent killed by SIGKILL, which no handler sees, while its child's module is still
    importing: the child ends within a few seconds (`tools.measured_child`: on Linux the kernel's
    parent-death signal, PR_SET_PDEATHSIG(2const); everywhere the parent check, made before the
    module is imported). Before, the child tied itself to its parent only after its imports, so a
    slow import of torch left it running (the latency child "outlived its parent" on the pod,
    2026-12-31)."""
    (tmp_path / "slow_import.py").write_text(SLOW_IMPORT)
    environment = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT), str(ROOT / "src")]),
    }
    parent = subprocess.Popen([sys.executable, "-c", SPAWNER], cwd=ROOT, env=environment,
                              stdout=subprocess.PIPE, text=True)  # fmt: skip
    try:
        child = int(parent.stdout.readline())
        time.sleep(1.0)  # the child is in its module's import
        assert alive(child)
        parent.kill()
        parent.wait(timeout=30)
        deadline = time.monotonic() + 5
        while alive(child) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not alive(child), f"the child {child} outlived its parent"
    finally:
        if parent.poll() is None:
            parent.kill()


@pytest.mark.skipif(sys.platform != "linux", reason="prctl(2) is Linux's")
def test_on_linux_a_measured_child_holds_the_parent_death_signal(tmp_path):
    """PR_GET_PDEATHSIG (2) of a process started through `tools.measured_child` reads SIGKILL."""
    (tmp_path / "read_signal.py").write_text(
        "import ctypes\nlibc = ctypes.CDLL(None)\nfound = ctypes.c_int(0)\n"
        "libc.prctl(2, ctypes.byref(found), 0, 0, 0)\nprint(found.value)\n"
    )
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT)])}
    from tools import measured_child

    done = subprocess.run(measured_child.command("read_signal"), cwd=ROOT, env=environment,
                          capture_output=True, text=True, check=True)  # fmt: skip
    assert int(done.stdout) == signal.SIGKILL


def test_m1s_child_times_the_evaluation_only_when_asked(monkeypatch):
    """With --evaluate 0 no evaluation runs at all; with 1, the warm-up and timed ones."""
    adapter = type(step.ADAPTERS[step.Family.EBT])
    calls = []
    original = adapter.initial

    def initial(self, *args):
        calls.append(args)
        return original(self, *args)

    monkeypatch.setattr(adapter, "initial", initial)
    given = ["--dim", "8", "--depth", "1", "--seq", "8", "--batch", "2", "--model", "ebt",
             "--steps", "2", "--device", "cpu", "--evaluation-warmup", "1", "--repeats", "1",
             "--head-width", "4"]  # fmt: skip
    assert step.measure(step.parse([*given, "--evaluate", "0"]))["evaluation"] is None
    assert calls == []
    assert len(step.measure(step.parse(given))["evaluation"]["seconds"]) == 1
    assert len(calls) == 2


# M12: the metric parameters of item 8 (owner, 2026-11-29)

SYMBOLS = " abcdefghijklmnopqrstuvwxyz"


def tiny_splits(seed: int = 3) -> tuple:
    """A text of the 27 symbols, split like text8 (vocabulary, train, validation, test, sha)."""
    from equipoise.tasks.characters import Vocabulary

    generator = np.random.default_rng(seed)
    words = ["".join(generator.choice(list(SYMBOLS[1:]), generator.integers(1, 7)))
             for _ in range(40)]  # fmt: skip
    text = " ".join(generator.choice(words, 6000)) + " " + SYMBOLS
    train, validation, test = text[:20_000], text[20_000:24_000], text[24_000:30_000]
    return Vocabulary.of(SYMBOLS), train, validation, test, "tiny"


def js_by_hand(rows: list[str], reference: list[str], n: int) -> float:
    """The Jensen–Shannon divergence in bits of the n-gram frequencies within rows, written out."""
    from collections import Counter

    def counts(texts):
        return Counter(t[i : i + n] for t in texts for i in range(len(t) - n + 1))

    p, q = counts(rows), counts(reference)
    total_p, total_q = sum(p.values()), sum(q.values())
    value = 0.0
    for key in set(p) | set(q):
        a, b = p[key] / total_p, q[key] / total_q
        m = (a + b) / 2
        value += (a * math.log2(a / m) if a else 0) + (b * math.log2(b / m) if b else 0)
    return value / 2


def run_metric_choice(tmp_path, monkeypatch, extra=()):
    from tools.v11_budget import metric_choice

    monkeypatch.setattr(metric_choice, "load_splits", lambda directory: tiny_splits())
    out = tmp_path / "D"
    argv = ["metric-choice", str(out), "--sample-length", "16", "--sample-count", "30",
            "--ngram-orders", "3", "4", "--markov-orders", "2", "5", "--judge-orders", "2", "3",
            *extra]  # fmt: skip
    return main(argv), out, argv


def test_m12_records_the_divergences_the_ncd_and_the_judges_orders_by_hand(tmp_path, monkeypatch):
    """A tiny setting: one Jensen–Shannon divergence (the floor at n = 3 of repeat 0) and one NCD
    (held-out of repeat 1) recomputed by hand from the windows of the declared seeds, with lzma
    directly; the judge's BPC as `choose_order` gives it; the table regenerates; the schema
    holds; the command is recorded with its own fingerprint."""
    import lzma

    from equipoise.experiments.sample_quality import window_starts
    from equipoise.metrics.ngram import build_ngram, choose_order
    from tools.v11_budget import metric_choice

    code, out, argv = run_metric_choice(tmp_path, monkeypatch)
    assert code == 0
    record = json.loads((out / metric_choice.RECORD).read_text())
    vocabulary, train, validation, test, _ = tiny_splits()
    seed = metric_choice.SEED
    reference_starts, floor_starts = window_starts(len(test), 30, 16, [seed, 0, 0], sets=2)
    assert not set(reference_starts) & set(floor_starts)  # two disjoint sets of windows
    reference = [test[s : s + 16] for s in reference_starts]
    floor = [test[s : s + 16] for s in floor_starts]
    for n in ("3", "4"):  # at each n of the setting
        found = record["repeat_values"]["0"]["divergence"]["floor"][n]
        assert found == pytest.approx(js_by_hand(floor, reference, int(n)), rel=1e-12)
    reference_1 = [test[s : s + 16] for s in window_starts(len(test), 30, 16, [seed, 1, 0], 2)[0]]
    (held_starts,) = window_starts(len(train), 30, 16, [seed, 1, 1])
    held = [train[s : s + 16] for s in held_starts]
    filters = [{"id": lzma.FILTER_LZMA2, "preset": 9, "dict_size": 64 * 2**20}]

    def size(data: bytes) -> int:
        return len(lzma.compress(data, format=lzma.FORMAT_XZ, filters=filters))

    x, y = "\n".join(held).encode(), "\n".join(reference_1).encode()
    by_hand = (size(x + y) - min(size(x), size(y))) / max(size(x), size(y))
    assert record["repeat_values"]["1"]["ncd"]["held-out"] == by_hand
    tokens = {name: metric_choice.encoded(text, vocabulary) for name, text in
              (("train", train), ("validation", validation))}  # fmt: skip
    choice = choose_order(tokens["train"], tokens["validation"], (2, 3), 27)
    recorded_bpc = [record["judge"][str(o)]["score"]["validation_bpc"] for o in (2, 3)]
    assert recorded_bpc == list(choice.validation_bpc)
    # by the models themselves, and the lowest BPC chosen
    assert recorded_bpc == [
        build_ngram(tokens["train"], o, 27).bits_per_character(tokens["validation"]) for o in (2, 3)
    ]
    assert record["judge_choice"] == (2, 3)[recorded_bpc.index(min(recorded_bpc))]
    assert record["judge_choice"] == choice.order
    assert record["compressor"] == ["xz", 9, 64 * 2**20]
    assert all(record["judge"][o]["score"]["nbytes"] > 0 for o in ("2", "3"))
    # every cell of 3 repeats × 4 row sets × 2 orders
    assert set(record["repeat_values"]) == {"0", "1", "2"}
    assert set(record["repeat_values"]["2"]["divergence"]) == {
        "floor",
        "held-out",
        "markov-2",
        "markov-5",
    }
    text = (out / metric_choice.TABLE).read_text()
    assert text == metric_choice.markdown(record)
    assert "separation (held-out − markov-5) / larger SD" in text
    assert record["command"] == argv and " ".join(argv) in text
    assert schema.problems(out) == []
    from test_published_reports import stage1_problems

    assert stage1_problems(out, tmp_path / "copy") == []
    table = out / metric_choice.TABLE
    table.write_text(text.replace("Chosen order", "Chosen  order"))
    assert stage1_problems(out, tmp_path / "copy2") == [f"{table} differs from its regeneration"]
    table.write_text(text)
    commands = json.loads((out / "command.json").read_text())
    assert commands["metric-choice"][0]["code_fingerprint"] == tool_fingerprint(
        "tools.v11_budget.metric_choice"
    )
    before = (out / metric_choice.RECORD).read_bytes()
    assert main(argv) == 0  # a finished record is resumed, not recomputed
    assert (out / metric_choice.RECORD).read_bytes() == before


def test_m12s_markov_chain_draws_only_continuations_the_training_split_has(monkeypatch):
    """Every (k + 1)-gram of an order-k chain's samples occurs in the training split; each row
    is the 24 characters generated after its seed, the first k characters of a training window,
    which the row does not contain: the seed and the row's first character form a training
    (k + 1)-gram."""
    from equipoise.metrics.ngram import codes
    from tools.v11_budget import metric_choice

    vocabulary, train, *_ = tiny_splits()
    tokens = metric_choice.encoded(train, vocabulary)
    for k in (2, 5):
        chain = metric_choice.fit_chain(tokens, k, 27)
        rows = metric_choice.markov_samples(chain, tokens, 40, 24, np.random.default_rng(k))
        assert rows.shape == (40, 24)  # only generated characters
        seen = set(codes(tokens, k + 1, 27).tolist())
        assert set(codes(rows, k + 1, 27).ravel().tolist()) <= seen
        starts = np.random.default_rng(k).integers(0, len(tokens) - k + 1, 40)
        seeds = tokens[np.add.outer(starts, np.arange(k))]
        joined = np.concatenate((seeds, rows), axis=1)
        assert set(codes(joined[:, : k + 1], k + 1, 27).ravel().tolist()) <= seen
        # the row continues its seed: the seed is the context, not the row's start
        assert not all(np.array_equal(row[:k], seed) for row, seed in zip(rows, seeds, strict=True))


def test_m12_resumes_from_the_settings_recorded_and_refuses_other_settings(tmp_path, monkeypatch):
    from tools.v11_budget import metric_choice

    code, out, _ = run_metric_choice(tmp_path, monkeypatch, ("--max-hours", "1e-9"))
    assert code == 3  # stopped between settings; the same command continues it
    code, out, argv = run_metric_choice(tmp_path, monkeypatch)
    assert code == 0 and json.loads((out / metric_choice.RECORD).read_text())["judge_choice"]
    argv[argv.index("--sample-count") + 1] = "31"
    with pytest.raises(SystemExit, match="other settings"):
        main(argv)


def test_the_held_out_rows_are_random_non_overlapping_windows_of_a_declared_seed():
    """Item 8 (owner, 2026-11-29): blocks of the sample length drawn without replacement, the
    sets disjoint, the same for the same seed; the stages' reference rows are those windows of
    their split, not its first rows."""
    from dataclasses import replace
    from types import SimpleNamespace

    from equipoise.experiments import generation_v11
    from equipoise.experiments.evaluation_config import FAST_EVALUATION
    from equipoise.experiments.sample_quality import (
        REFERENCE_SEED,
        reference_windows,
        window_starts,
    )

    first, second = window_starts(10_000, 50, 16, REFERENCE_SEED, sets=2)
    assert len(set(first) | set(second)) == 100 and all(s % 16 == 0 for s in (*first, *second))
    assert max((*first, *second)) + 16 <= 10_000 and list(first) == sorted(first)
    assert [list(s) for s in window_starts(10_000, 50, 16, REFERENCE_SEED, 2)] == [
        list(first),
        list(second),
    ]
    assert list(first) != list(range(0, 50 * 16, 16))  # random places, not the first rows
    with pytest.raises(ValueError, match="need 1300 blocks"):
        window_starts(10_000, 650, 16, REFERENCE_SEED, sets=2)
    vocabulary, _, _, test, _ = tiny_splits()
    evaluation = replace(FAST_EVALUATION, reference_split="test")
    rows = generation_v11.reference_rows(SimpleNamespace(vocabulary=vocabulary), evaluation,
                                         SimpleNamespace(test=test))  # fmt: skip
    (expected,) = reference_windows(vocabulary.encode(test), evaluation.sample_count,
                                    evaluation.sample_length)  # fmt: skip
    assert torch.equal(rows, expected)
    starts = window_starts(len(test), evaluation.sample_count, evaluation.sample_length)[0]
    assert [vocabulary.decode(row) for row in rows] == [
        test[s : s + evaluation.sample_length] for s in starts
    ]


def test_the_held_out_rows_are_as_many_as_the_samples():
    """Item 8 fixes the count of held-out rows as the count of samples: one field,
    `sample_count`, gives both, so the two cannot disagree."""
    import dataclasses
    from dataclasses import replace
    from types import SimpleNamespace

    from equipoise.experiments import generation_v11
    from equipoise.experiments.evaluation_config import FAST_EVALUATION, EvaluationConfig

    assert "reference_rows" not in {field.name for field in dataclasses.fields(EvaluationConfig)}
    vocabulary, _, _, test, _ = tiny_splits()
    for count in (3, 5):
        evaluation = replace(FAST_EVALUATION, reference_split="test", sample_count=count)
        rows = generation_v11.reference_rows(SimpleNamespace(vocabulary=vocabulary), evaluation,
                                             SimpleNamespace(test=test))  # fmt: skip
        assert rows.shape == (count, evaluation.sample_length)


def test_m12_samples_the_judge_model_by_the_inverse_of_its_distribution():
    """Each drawn character is the first symbol whose cumulative probability, from
    `NgramModel.distribution` of the last order − 1 characters, reaches the uniform draw of the
    same random stream; the seed, the first order − 1 characters of a training window, is the
    context only: each measured row is the model's continuation of it, without it."""
    from equipoise.metrics.ngram import build_ngram
    from tools.v11_budget import metric_choice

    vocabulary, train, *_ = tiny_splits()
    tokens = metric_choice.encoded(train, vocabulary)
    model = build_ngram(tokens, 3, 27)
    rows = metric_choice.judge_samples(model, tokens, 4, 12, np.random.default_rng(7))
    generator = np.random.default_rng(7)
    starts = generator.integers(0, len(tokens) - 2 + 1, 4)
    expected = np.zeros((4, 2 + 12), dtype=np.int64)
    expected[:, :2] = tokens[np.add.outer(starts, np.arange(2))]
    for position in range(2, 2 + 12):
        draws = generator.random(4)
        for row in range(4):
            cumulative = np.cumsum(model.distribution(expected[row, position - 2 : position]))
            expected[row, position] = int(np.argmax(cumulative >= draws[row] * cumulative[-1]))
    assert rows.shape == (4, 12)  # sample_length generated characters, the seed left out
    assert np.array_equal(rows, expected[:, 2:])


def test_m12_records_the_divergence_floors_inputs_by_hand(tmp_path, monkeypatch):
    """Rule (a): the mean over the draws of the judge model's divergence; rule (b): the standard
    deviation over the draws of the divergence between two disjoint sets of test windows (each
    draw's disjoint pair recomputed by hand at n = 8); the floor `divergence_floor` gives. Fewer
    than 10 draws are refused."""
    from equipoise.experiments.sample_quality import window_starts
    from equipoise.statistics import divergence_floor
    from tools.v11_budget import metric_choice

    code, out, _ = run_metric_choice(tmp_path, monkeypatch, ("--floor-ngram-order", "4"))
    assert code == 0
    record = json.loads((out / metric_choice.RECORD).read_text())
    _, _, _, test, _ = tiny_splits()
    seed = metric_choice.SEED
    floor_js = []
    for d in range(10):
        reference, floor = window_starts(len(test), 30, 16, [seed, 3, d, 0], sets=2)
        by_hand = js_by_hand([test[s : s + 16] for s in floor],
                             [test[s : s + 16] for s in reference], 4)  # fmt: skip
        assert record["floor_values"][str(d)]["floor"]["js"] == pytest.approx(by_hand, rel=1e-12)
        floor_js.append(by_hand)
    model_js = [record["floor_values"][str(d)]["model"]["js"] for d in range(10)]
    mean = sum(floor_js) / 10
    sd = math.sqrt(sum((x - mean) ** 2 for x in floor_js) / 9)
    inputs = record["floor_inputs"]["ngram_divergence"]
    assert inputs["held_out_sd"] == pytest.approx(sd, rel=1e-9)
    # rule (a)'s gap is measured from held-out text: the model's divergence minus held-out's
    assert inputs["model_divergence"] == pytest.approx(sum(model_js) / 10, rel=1e-12)
    assert inputs["held_out_divergence"] == pytest.approx(mean, rel=1e-12)
    assert inputs["model_gap"] == pytest.approx(sum(model_js) / 10 - mean, rel=1e-9)
    if inputs["model_gap"] >= 0:
        assert inputs["floor"] == divergence_floor(inputs["model_gap"], inputs["held_out_sd"])
    else:
        assert inputs["floor"] is None and "negative model_gap" in inputs["refused"]
    assert set(record["floor_inputs"]) == {"ngram_divergence", "ncd"}
    assert "## The divergence floor's inputs" in (out / metric_choice.TABLE).read_text()
    with pytest.raises(SystemExit, match="at least 10 draws"):
        run_metric_choice(tmp_path / "few", monkeypatch, ("--floor-draws", "9"))


def test_m12_records_a_negative_gap_with_its_refusal_and_no_floor():
    """A floor model closer to the reference than held-out text: the gap is negative, so
    `divergence_floor` refuses it by name and the record holds no floor, with the refusal."""
    from tools.v11_budget import metric_choice

    draws = {
        str(d): {"floor": {"js": 0.30 + d / 1000, "ncd": 0.90},
                 "model": {"js": 0.25, "ncd": 0.95 + d / 1000}}
        for d in range(10)
    }  # fmt: skip
    inputs = metric_choice.floor_inputs({"floor_draws": 10, "floor_values": draws})
    js, ncd = inputs["ngram_divergence"], inputs["ncd"]
    assert js["model_gap"] == pytest.approx(0.25 - 0.3045) and js["floor"] is None
    assert "negative model_gap" in js["refused"] and "closer to the reference" in js["refused"]
    assert ncd["model_gap"] == pytest.approx(0.9545 - 0.90) and ncd["refused"] is None
    assert ncd["floor"] == pytest.approx(max(0.1 * 0.0545, 0.0))
    assert (
        metric_choice.floor_inputs({"floor_draws": 10, "floor_values": {"0": draws["0"]}}) is None
    )


def test_m12_refuses_a_record_of_other_code_and_the_schema_reads_its_stamp(tmp_path, monkeypatch):
    """A record and invocation of other code are refused before any work, left as they were
    (a directory holds the records of one code; owner, 2026-12-03: discard first, then make it
    again); the schema check finds a record whose stamp is not that of the last invocation, and
    an invocation of other code beside a live one."""
    from tools.v11_budget import metric_choice

    code, out, argv = run_metric_choice(tmp_path, monkeypatch)
    assert code == 0
    path = out / metric_choice.RECORD
    record = json.loads(path.read_text())
    record["code_fingerprint"] = "older code"
    path.write_text(json.dumps(record))
    commands = json.loads((out / "command.json").read_text())
    commands["metric-choice"][0]["code_fingerprint"] = "older code"
    (out / "command.json").write_text(json.dumps(commands))
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="metric-choice was run in this directory by other code"):
        main(argv)
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()} == before
    assert schema.problems(out) == []  # one code: the older one, in its record and invocation
    record["code_fingerprint"] = "another"
    path.write_text(json.dumps(record))
    assert schema.problems(out) == [f"{path}: not written by the code of the last metric-choice"]
    commands["metric-choice"].append({**commands["metric-choice"][0], "code_fingerprint": "new"})
    (out / "command.json").write_text(json.dumps(commands))
    assert f"{out / 'command.json'}: metric-choice was run by more than one code fingerprint" in (
        schema.problems(out)
    )


# The measurement unit after the second unit failed (owner, 2026-11-30).

STDIN_PROBE = """
import os, stat
path = os.environ.get("EQUIPOISE_TEST_STDIN_LOG")
if path:
    try:
        found = os.fstat(0)
        null = os.stat(os.devnull)
        kind = ("devnull" if stat.S_ISCHR(found.st_mode) and found.st_rdev == null.st_rdev
                else "other")
    except OSError:
        kind = "closed"
    with open(path, "a") as log:
        log.write(f"{os.getpid()} {kind}\\n")
"""
"""A sitecustomize that records, for every Python process started, what its standard input is."""


@pytest.mark.parametrize("subcommand", ["measure", "latency"])
def test_a_measured_child_runs_with_the_parents_stdin_closed(tmp_path, subcommand):
    """The tool started with its standard input closed, as a terminal gone away leaves it: every
    measured child reads /dev/null instead, and the measurement completes. A child given the
    tool's standard input would start with it closed (the probe records "closed")."""
    probe = tmp_path / "probe"
    probe.mkdir()
    (probe / "sitecustomize.py").write_text(STDIN_PROBE)
    log = tmp_path / "stdin.log"
    out = tmp_path / "stage1"
    arguments = {
        "measure": ["--context", "8", "--comparison-sizes", "--micro-batches", "2", "--steps",
                    "2", "--repeats", "1", *SOAK],
        "latency": ["--batches", "1", "--timings", "1", "--repeats", "1",
                    "--characters", "2", "--knobs", "1", "--lengths", "2",
                    "--generation-repeats", "1"],
    }[subcommand]  # fmt: skip
    command = [sys.executable, "-m", "tools.v11_budget", subcommand, str(out), *TINY,
               "--device", "cpu", *NO_WAIT, *arguments]  # fmt: skip
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONPATH": os.pathsep.join([str(probe), str(ROOT)]),
                   "EQUIPOISE_TEST_STDIN_LOG": str(log)}  # fmt: skip
    finished = subprocess.run(
        ["sh", "-c", 'exec 0<&- "$@"', "sh", *command], cwd=ROOT, env=environment,
        capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    assert finished.returncode == 0, finished.stderr
    kinds = [line.split()[1] for line in log.read_text().splitlines()]
    assert kinds[0] == "closed"  # the tool itself
    assert len(kinds) > 1 and set(kinds[1:]) == {"devnull"}  # every measured child
    records = "hardware.jsonl" if subcommand == "measure" else "latency.jsonl"
    assert read_lines(out / records)


def test_a_tool_started_under_nohup_survives_sighup_and_ends_on_sigterm(tmp_path):
    """Started with SIGHUP ignored, as `nohup` starts it, the tool keeps it ignored: closing the
    terminal leaves the unit running. SIGTERM still ends it, its child killed."""
    parent = subprocess.Popen(
        [sys.executable, "-m", "tools.v11_budget", "measure", str(tmp_path / "stage1"), *TINY,
         "--device", "cpu", *LONG["measure"]],
        cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN),
    )  # fmt: skip
    try:
        child = child_of(parent.pid)
        parent.send_signal(signal.SIGHUP)
        time.sleep(3)
        assert parent.poll() is None and alive(child)
        parent.send_signal(signal.SIGTERM)
        assert parent.wait(timeout=30) == 128 + signal.SIGTERM
        deadline = time.monotonic() + 10
        while alive(child) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not alive(child)
    finally:
        if parent.poll() is None:
            parent.kill()


class FakeMachine:
    """A load source, a clock and a sleep: each sleep advances the clock, each reading of the
    load takes the next value (the last one repeated)."""

    def __init__(self, loads):
        self.loads, self.now, self.sleeps, self.readings = list(loads), 0.0, [], 0

    def load(self):
        self.readings += 1
        return self.loads.pop(0) if len(self.loads) > 1 else self.loads[0]

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def clock(self):
        return self.now


def settle_with(machine, threshold=2.0, minutes=30.0):
    from tools.v11_budget.common import settle

    return settle(threshold, minutes, machine.load, machine.sleep, machine.clock)


def test_the_wait_reads_the_load_every_30_s_until_it_is_at_or_below_the_threshold():
    machine = FakeMachine([3.5, 2.4, 2.0, 0.5])
    record = settle_with(machine)
    assert machine.sleeps == [30, 30]  # 2.0 is at the threshold: it starts there
    assert record == {"load_threshold": 2.0, "limit_minutes": 30.0, "waited_seconds": 60,
                      "load_at_start": 2.0, "settled": True}  # fmt: skip
    machine = FakeMachine([1.2])
    assert settle_with(machine)["waited_seconds"] == 0 and machine.sleeps == []


def test_the_wait_ends_at_its_limit_and_records_that_the_load_had_not_settled():
    machine = FakeMachine([4.0])
    record = settle_with(machine, minutes=1.25)
    assert machine.sleeps == [30, 30, 15]  # never past the limit
    assert record == {"load_threshold": 2.0, "limit_minutes": 1.25, "waited_seconds": 75,
                      "load_at_start": 4.0, "settled": False}  # fmt: skip
    machine = FakeMachine([4.0])
    assert settle_with(machine, minutes=0) == {
        "load_threshold": 2.0, "limit_minutes": 0, "waited_seconds": 0, "load_at_start": 4.0,
        "settled": False}  # fmt: skip
    assert machine.sleeps == []


def test_m1_waits_before_its_first_setting_only_and_records_the_wait(
    tmp_path, fake_child, monkeypatch
):
    from tools.v11_budget import common

    machine = FakeMachine([3.0, 2.5, 1.5])
    order = []

    def load():
        order.append(("load", fake_child.exists()))
        return machine.load()

    monkeypatch.setattr(common, "one_minute_load", load)
    monkeypatch.setattr(common.time, "sleep", machine.sleep)
    monkeypatch.setattr(common.time, "monotonic", machine.clock)
    out = tmp_path / "stage1"
    assert measure(out, "--settle-minutes", "30", "--settle-load", "2") == 0
    assert order == [("load", False)] * 3  # every reading before the first setting's process
    assert fake_child.read_text().split() == tiny_order()
    (invocation,) = json.loads((out / "command.json").read_text())["measure"]
    assert invocation["settle"] == {"load_threshold": 2.0, "limit_minutes": 30.0,
                                    "waited_seconds": 60, "load_at_start": 1.5,
                                    "settled": True}  # fmt: skip
    assert not [p for p in schema.problems(out) if "command.json" in p]  # the fake records
    assert measure(out, "--settle-minutes", "30") == 0  # nothing left to measure: no wait
    assert len(order) == 3
    _, again = json.loads((out / "command.json").read_text())["measure"]
    assert "settle" not in again


def test_m6_waits_in_its_child_before_its_first_setting_and_records_the_wait(tmp_path, monkeypatch):
    """The measuring process of latency (`latency.measure`), run here in this process with the
    fake load source."""
    from tools.v11_budget import common

    machine = FakeMachine([9.0])
    monkeypatch.setattr(common, "one_minute_load", machine.load)
    monkeypatch.setattr(common.time, "sleep", machine.sleep)
    monkeypatch.setattr(common.time, "monotonic", machine.clock)
    out = tmp_path / "stage1"
    argv = ["latency", str(out), *TINY, "--device", "cpu", "--batches", "1", "--timings", "1",
            "--repeats", "1", "--characters", "2", "--knobs", "1",
            "--lengths", "2", "--generation-repeats", "1", "--settle-minutes", "1"]  # fmt: skip
    args = v11_main_parse(argv)
    common.begin(
        out,
        "latency",
        latency.__name__,
        argv,
        {"torch": torch.__version__, "device_type": "cpu", "gpu": None},
    )
    assert latency.measure(args)
    (invocation,) = json.loads((out / "command.json").read_text())["latency"]
    assert invocation["settle"] == {"load_threshold": 1.5, "limit_minutes": 1.0,
                                    "waited_seconds": 60, "load_at_start": 9.0,
                                    "settled": False}  # fmt: skip
    assert len(read_lines(out / "latency.jsonl")) == 2 and schema.problems(out) == []


def test_only_the_timing_subcommands_wait_for_a_settled_machine(tmp_path, monkeypatch):
    from tools.v11_budget import common
    from tools.v11_budget.__main__ import SUBCOMMANDS

    for name in set(SUBCOMMANDS) - {"measure", "latency", "energy-check"}:
        with pytest.raises(SystemExit):
            v11_main_parse([name, str(tmp_path), "--settle-load", "1"])

    def no_load():
        raise AssertionError("flops read the load")

    monkeypatch.setattr(common, "one_minute_load", no_load)
    out = tmp_path / "stage1"
    assert main(["flops", str(out), "--sizes", "8x1", "--head-width", "4", "--context", "8",
                 "--steps", "2"]) == 0  # fmt: skip
    assert "settle" not in json.loads((out / "command.json").read_text())["flops"][0]


def test_a_settle_record_is_refused_outside_the_timing_subcommands_or_with_other_fields(
    tmp_path,
):
    out = tmp_path / "stage1"
    out.mkdir()
    base = {"argv": [], "version": "0", "started": "t", "code_fingerprint": "f"}
    wait = {"load_threshold": 2.0, "limit_minutes": 30, "waited_seconds": 0,
            "load_at_start": 1.0, "settled": True}  # fmt: skip
    (out / "command.json").write_text(json.dumps({"measure": [{**base, "settle": wait}]}))
    assert schema.problems(out) == []
    for commands in ({"flops": [{**base, "settle": wait}]},
                     {"measure": [{**base, "settle": {**wait, "extra": 1}}]}):  # fmt: skip
        (out / "command.json").write_text(json.dumps(commands))
        assert schema.problems(out) == [f"{out / 'command.json'}: an invocation of "
                                        f"{next(iter(commands))} has other fields"]  # fmt: skip


def discard(out: Path, *subcommands: str) -> int:
    return main(["discard", str(out), "--subcommands", *subcommands, "--reason", "unsettled",
                 "--moved-to", "elsewhere"])  # fmt: skip


def test_discarding_m1_needs_its_records_moved_out_and_marks_every_invocation(tmp_path, fake_child):
    out = tmp_path / "stage1"
    assert measure(out) == 0 and measure(out) == 0
    before = (out / "command.json").read_text()
    with pytest.raises(ValueError, match=r"move .*oom\.jsonl.* to elsewhere first"):
        discard(out, "measure")
    with pytest.raises(ValueError, match="no invocation of latency to discard"):
        discard(out, "latency")
    assert (out / "command.json").read_text() == before  # a refused discard records nothing
    moved = tmp_path / "moved"
    moved.mkdir()
    for name in ("hardware.jsonl", "oom.jsonl", "memory.json", "timing.log",
                 "measure-stderr.log"):  # fmt: skip
        (out / name).rename(moved / name)
    assert discard(out, "measure") == 0
    recorded = json.loads((out / "command.json").read_text())
    (by,) = recorded["discard"]
    moved_to = "outside the repository, folder elsewhere"
    assert [i["discarded"] for i in recorded["measure"]] == [
        {"reason": "unsettled", "moved_to": moved_to, "by": by["started"]}] * 2  # fmt: skip
    assert [{k: v for k, v in i.items() if k != "discarded"} for i in recorded["measure"]] == (
        json.loads(before)["measure"])  # the history is kept whole  # fmt: skip
    assert schema.problems(out) == []
    (moved / "oom.jsonl").rename(out / "oom.jsonl")
    assert schema.problems(out) == [f"{out}: oom.jsonl of a discarded measure"]


def test_a_discard_records_no_path_only_that_the_records_left_the_repository(tmp_path, fake_child):
    """The record names the folder the records were moved to, never a path: --moved-to takes a
    folder's name, and a value with a path separator is refused before anything is recorded."""
    out = tmp_path / "stage1"
    assert measure(out) == 0
    for name in ("hardware.jsonl", "oom.jsonl", "memory.json", "timing.log",
                 "measure-stderr.log"):  # fmt: skip
        (out / name).rename(tmp_path / name)
    before = (out / "command.json").read_text()
    with pytest.raises(ValueError, match="the name of the folder, not a path"):
        main(["discard", str(out), "--subcommands", "measure", "--reason", "r",
              "--moved-to", str(tmp_path / "folder")])  # fmt: skip
    assert (out / "command.json").read_text() == before
    assert main(["discard", str(out), "--subcommands", "measure", "--reason", "r",
                 "--moved-to", "discarded-m1"]) == 0  # fmt: skip
    recorded = json.loads((out / "command.json").read_text())
    argv = recorded["discard"][0]["argv"]
    assert argv[argv.index("--moved-to") + 1] == "discarded-m1"
    marks = [i["discarded"]["moved_to"] for i in recorded["measure"]]
    assert marks == ["outside the repository, folder discarded-m1"]


def test_m5_can_be_discarded_once_its_records_are_moved_out(tmp_path):
    out = tmp_path / "stage1"
    assert main(["flops", str(out), *TINY, "--context", "8", "--steps", "2"]) == 0
    with pytest.raises(ValueError, match=r"move flops\.jsonl, flops\.md"):
        discard(out, "flops")
    for name in ("flops.jsonl", "flops.md"):
        (out / name).rename(tmp_path / name)
    assert discard(out, "flops") == 0
    assert all("discarded" in i for i in json.loads((out / "command.json").read_text())["flops"])
    assert schema.problems(out) == []
    assert main(["flops", str(out), *TINY, "--context", "8", "--steps", "2"]) == 0  # a rerun
    assert schema.problems(out) == []


def test_discards_by_two_codes_are_accepted_since_a_discard_writes_no_record(tmp_path):
    """The one-fingerprint rule keeps a directory's records of one code; `discard` writes no
    record, only marks, so a later discard by newer code is accepted."""
    out = tmp_path / "stage1"
    out.mkdir()
    base = {"argv": [], "version": "0", "started": "t"}
    discards = [{**base, "code_fingerprint": "old"}, {**base, "code_fingerprint": "new"}]
    (out / "command.json").write_text(json.dumps({"discard": discards}))
    assert schema.problems(out) == []
    (out / "command.json").write_text(json.dumps({"flops": discards}))
    assert schema.problems(out) == [
        f"{out / 'command.json'}: flops was run by more than one code fingerprint"
    ]


def test_m12_can_be_discarded_once_its_records_are_moved_out(tmp_path):
    """M12 (`metric-choice`), self-stamped, is discarded as M5 is: refused while its records are
    in the directory; once they are moved out every invocation is marked, the schema accepts the
    directory without them, and a later run's record is checked against the last live
    invocation."""
    out = tmp_path / "stage1"
    out.mkdir()
    base = {"argv": [], "version": "0", "started": "t"}
    path = out / "command.json"
    path.write_text(json.dumps({"metric-choice": [{**base, "code_fingerprint": "a"},
                                                  {**base, "code_fingerprint": "b"}]}))  # fmt: skip
    for name in ("metric_choice.json", "metric_choice.md"):
        (out / name).write_text("{}")
    with pytest.raises(ValueError, match=r"move metric_choice\.json, metric_choice\.md"):
        discard(out, "metric-choice")
    for name in ("metric_choice.json", "metric_choice.md"):
        (out / name).rename(tmp_path / name)
    assert discard(out, "metric-choice") == 0
    recorded = json.loads(path.read_text())
    assert all("discarded" in i for i in recorded["metric-choice"])
    assert schema.problems(out) == []
    recorded["metric-choice"].append({**base, "code_fingerprint": "c"})
    path.write_text(json.dumps(recorded))
    (out / "metric_choice.json").write_text(json.dumps({"code_fingerprint": "c"}))
    assert [p for p in schema.problems(out) if "not written by the code" in p] == []
    (out / "metric_choice.json").write_text(json.dumps({"code_fingerprint": "b"}))
    assert any("not written by the code of the last metric-choice" in p
               for p in schema.problems(out))  # fmt: skip


def test_the_schema_reads_a_discarded_timing_as_the_tool_marks_it(tmp_path):
    out = tmp_path / "stage1"
    out.mkdir()
    base = {"argv": [], "version": "0", "started": "t", "code_fingerprint": "old"}
    mark = {"reason": "r", "moved_to": "m", "by": "t2"}
    path = out / "command.json"
    # a fresh measurement after a discarded one, by other code: accepted
    path.write_text(json.dumps({"measure": [{**base, "discarded": mark},
                                            {**base, "code_fingerprint": "new"}]}))  # fmt: skip
    assert schema.problems(out) == []
    path.write_text(json.dumps({"measure": [{**base, "code_fingerprint": "new"},
                                            {**base, "discarded": mark}]}))  # fmt: skip
    assert f"{path}: a discarded measure follows one that is not" in schema.problems(out)
    path.write_text(json.dumps({"measure": [{**base, "discarded": {"reason": "r"}}]}))
    assert schema.problems(out) == [f"{path}: an invocation of measure has other fields"]
    path.write_text(json.dumps({"flops": [{**base, "discarded": mark}]}))
    assert schema.problems(out) == []  # M5 can be discarded (2026-12-01); it waits for no load
    path.write_text(json.dumps({"prefixes": [{**base, "discarded": mark}]}))
    assert schema.problems(out) == [f"{path}: an invocation of prefixes has other fields"]


def m1_run(directory: Path, medians: dict, loads: float, out_of_memory=()) -> Path:
    directory.mkdir()
    (directory / "hardware.jsonl").write_text("".join(
        json.dumps({"key": key, "forward_backward": {"median": median},
                    "conditions": {"load_average": [loads, 0.0, 0.0]}}) + "\n"
        for key, median in medians.items()))  # fmt: skip
    (directory / "oom.jsonl").write_text("".join(
        json.dumps({"key": key, "exit": 137, "reason": "out of memory"}) + "\n"
        for key in out_of_memory))  # fmt: skip
    return directory


def test_compare_m1_gives_each_settings_ratio_and_loads_and_whether_all_lie_within_10_percent(
    tmp_path, capsys
):
    from tools.v11_budget.compare import compare_m1

    first = m1_run(tmp_path / "a", {"s1": 1.0, "s2": 2.0, "s3": 1.0}, 1.5, ["big"])
    second = m1_run(tmp_path / "b", {"s1": 1.099, "s2": 2.0 / 1.099, "s3": 1.0}, 0.5, ["big"])
    result = compare_m1(first, second)
    assert [(r["key"], r["within"]) for r in result["rows"]] == [
        ("s1", True), ("s2", True), ("s3", True), ("big", True)]  # fmt: skip
    assert result["rows"][0]["ratio"] == pytest.approx(1.099)
    assert (result["rows"][0]["first_load"], result["rows"][0]["second_load"]) == (1.5, 0.5)
    assert result["repeatable"]
    for changed, expected in (({"s1": 1.101}, "s1"), ({"s2": 2.0 / 1.101}, "s2")):
        other = tmp_path / f"c-{expected}"
        m1_run(other, {"s1": 1.099, "s2": 2.0 / 1.099, "s3": 1.0, **changed}, 0.5, ["big"])
        result = compare_m1(first, other)
        assert not result["repeatable"]
        assert [r["key"] for r in result["rows"] if not r["within"]] == [expected]
    short = m1_run(tmp_path / "d", {"s1": 1.0, "s2": 2.0, "big": 9.0}, 0.5)  # s3 missing
    result = compare_m1(first, short)
    assert {r["key"]: r["status"] for r in result["rows"] if not r["within"]} == {
        "s3": ["measured", "missing"], "big": ["out of memory", "measured"]}  # fmt: skip
    assert main(["compare-m1", str(first), str(second)]) == 0
    printed = capsys.readouterr().out
    assert "| s1 | 1.0000 | 1.0990 | 1.099 | 1.50 | 0.50 | — | — | — | — | — | — | yes |" in printed
    empty = "| — | — | — | — | — | — | — | — | yes |"
    assert "| big | — | — | out of memory / out of memory " + empty in printed
    assert printed.endswith("every setting within 10%: yes\n")
    assert not (first / "command.json").exists() and not (second / "command.json").exists()


@pytest.mark.parametrize("subcommand", ["measure", "latency"])
def test_the_timing_subcommands_wait_for_a_load_of_1_5_for_at_most_15_minutes_by_default(
    tmp_path, subcommand
):
    args = v11_main_parse([subcommand, str(tmp_path)])
    assert (args.settle_load, args.settle_minutes) == (1.5, 15.0)


# The dry run of the launch path (owner, 2026-11-30).


def test_a_dry_run_of_m1_measures_the_first_size_micro_batch_and_k_only(tmp_path, fake_child):
    out = tmp_path / "dry"
    assert measure(out, "--sizes", "8x1", "16x1", "--micro-batches", "2", "4",
                   "--steps", "2", "3", "--comparison-sizes", "8x1", "--dry-run") == 0  # fmt: skip
    measured = {r["key"] for r in read_lines(out / "hardware.jsonl")} | {
        r["key"] for r in read_lines(out / "oom.jsonl")}  # fmt: skip
    assert measured == {"8x1 S8 B2 autoregressive", "8x1 S8 B2 ebt k2"}
    args = v11_main_parse(["measure", str(out), "--dry-run"])
    measure_module.dry_grid(args)
    assert [measure_module.name(f) for f in measure_module.grid(args)] == [
        "128x4 S256 B8 autoregressive", "128x4 S256 B8 ebt k2"]  # fmt: skip
    (invocation,) = json.loads((out / "command.json").read_text())["measure"]
    assert "--dry-run" in invocation["argv"]


def test_a_dry_run_of_m6_measures_its_first_timing_setting_only(tmp_path):
    out = tmp_path / "dry"
    argv = ["latency", str(out), *TINY, "--device", "cpu", "--batches", "1", "2",
            "--timings", "2", "--repeats", "1", "--characters", "2",
            "--knobs", "1", "2", "--lengths", "2", "--generation-repeats", "1", *NO_WAIT,
            "--dry-run"]  # fmt: skip
    assert main(argv) == 0
    (record,) = read_lines(out / "latency.jsonl")
    assert (record["family"], record["knob"], record["batch"], record["timing"]) == (
        "autoregressive", 1, 1, 0)  # fmt: skip
    assert not (out / "generation.jsonl").exists()


@pytest.mark.parametrize("subcommand", ["measure", "latency"])
def test_a_dry_run_refuses_an_output_under_results(subcommand, tmp_path, monkeypatch):
    """The refusal reads the repository's results/; here it is pointed at a temporary one, so
    that a dry run the check failed to refuse writes nothing into the repository."""
    from tools.v11_budget import common

    assert common.RESULTS == ROOT / "results"
    results = tmp_path / "results"
    monkeypatch.setattr(common, "RESULTS", results)
    monkeypatch.chdir(ROOT)  # the measuring children import the tools from here
    tiny = [*TINY, "--device", "cpu", *NO_WAIT, "--repeats", "1", "--dry-run",
            *(SOAK if subcommand == "measure" else [])]  # fmt: skip
    relative = os.path.relpath(results / "v1.1-stage1" / "dry", ROOT)
    for output in (relative, str(results / "dry")):
        with pytest.raises(ValueError, match="a dry run writes into a scratch directory"):
            main([subcommand, output, *tiny])
    assert not results.exists()
    assert main([subcommand, str(tmp_path / "scratch"), *tiny]) == 0  # elsewhere it runs


def test_compare_m1_reads_two_dry_runs(tmp_path, capsys):
    runs = []
    for name in ("first", "second"):
        runs.append(tmp_path / name)
        assert measure(runs[-1], "--repeats", "1", "--dry-run") == 0
    assert main(["compare-m1", *map(str, runs)]) == 0
    printed = capsys.readouterr().out
    assert "| 8x1 S8 B2 autoregressive |" in printed and "| 8x1 S8 B2 ebt k2 |" in printed
    assert "2 settings measured in both" in printed


@pytest.mark.parametrize(
    "message",
    [
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
        "RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`",
        "RuntimeError: cuDNN error: CUDNN_STATUS_ALLOC_FAILED",
    ],
)
def test_a_cuda_allocation_failure_is_an_out_of_memory_recorded_with_its_message(tmp_path, message):
    """On CUDA PyTorch's OutOfMemoryError and cuBLAS's and cuDNN's allocation failures are out of
    memory (owner, 2026-12-03); M1 records the line with the result."""
    assert measurement.is_out_of_memory(1, f"Traceback (most recent call last):\\n{message}\\n")
    script = f"import sys; print({message!r}, file=sys.stderr); sys.exit(1)"
    with pytest.raises(measurement.DoesNotFit):
        measurement.run_measurement(
            tmp_path, [sys.executable, "-c", script], dict(os.environ), {}, 60, name="s",
            records="x.jsonl", with_message=True,
        )  # fmt: skip
    (line,) = [json.loads(x) for x in (tmp_path / "oom.jsonl").read_text().splitlines()]
    assert line == {"key": "s", "exit": 1, "reason": "out of memory", "message": message}
    assert schema.problems(tmp_path) == []


def test_a_pricing_run_times_each_setting_once_alone_and_m1b_says_what_is_not_priced(tmp_path):
    """`latency --pricing` (owner, 2026-12-03): one timing per setting; a directory never holds
    a pricing run beside M6's repeatability timings; M1b prices the evaluation from it, says
    that repeatability is not measured, and names every size it does not price."""
    out = tmp_path / "stage1"
    assert measure(out, "--repeats", "2", "--micro-batches", "2", "4") == 0
    common_args = [*TINY, "--device", "cpu", "--batches", "1", "2", "--repeats", "2",
                   "--characters", "4", "--knobs", "1", "2", "--lengths", "4", "6",
                   "--generation-repeats", "2", *NO_WAIT]  # fmt: skip
    assert main(["latency", str(out), *common_args, "--pricing"]) == 0
    timings = read_lines(out / "latency.jsonl")
    assert len(timings) == 2 * 2 * 2 and {r["timing"] for r in timings} == {0}
    before = (out / "command.json").read_text()
    with pytest.raises(ValueError, match="holds latency records of the other kind"):
        main(["latency", str(out), *common_args, "--timings", "2"])
    assert (out / "command.json").read_text() == before
    assert main(["project", str(out), "--sizes", "8x1", "16x1", "--steps", "2", "--context", "8",
                 "--batches", "4", "--seeds", "5", "--c6-batches", "1", "2", "--c2-batch", "2",
                 "--c3-batch", "1", "--c6-knobs", "1", "2", "--sample-length", "4",
                 "--c6-characters", "6"]) == 0  # fmt: skip
    result = json.loads((out / "projection.json").read_text())
    assert result["pricing"] and result["repeatability"] == []
    assert result["evaluation_not_priced"] == []
    text = (out / "projection.md").read_text()
    assert "Priced from M6/M7's pricing run (one timing per setting)" in text
    assert "(a pricing run: one timing per setting; repeatability not measured)" in text
    assert "Not priced, so not in any total above: none." in text
    unpriced = ["project", str(out), "--sizes", "8x1", "--steps", "2", "--context", "8",
                "--batches", "4", "--seeds", "5", "--sample-length", "64"]  # fmt: skip
    assert main(unpriced) == 0
    text = (out / "projection.md").read_text()
    assert "Not priced, so not in any total above: 8x1 (M6 or M7 did not measure" in text


# The order and the attribution of the timings (owner, 2027-01-01)


def test_the_measured_order_is_drawn_from_its_seed_within_each_size_and_reproducible():
    """`common.measurement_order`: the sizes in their given order, each size's settings in an
    order drawn from the seed, the same for the same seed and another for another seed."""
    settings = [(size, index) for size in ("a", "b") for index in range(20)]
    first = common.measurement_order(settings, lambda setting: setting[0], 0)
    assert first == common.measurement_order(settings, lambda setting: setting[0], 0)
    assert [position for position, _ in first] == list(range(40))
    assert [setting[0] for _, setting in first] == ["a"] * 20 + ["b"] * 20
    assert sorted(setting for _, setting in first) == settings
    assert [setting for _, setting in first] != settings
    other = common.measurement_order(settings, lambda setting: setting[0], 1)
    assert [s for _, s in other] != [s for _, s in first]


def test_m1s_default_order_interleaves_the_families_within_each_size():
    """In the default grid, within each size and context, the autoregressive settings are not all
    measured before the EBT's, nor after: the families share the drift of the hours. Before,
    each size ran the autoregressive model first, then the EBT at k = 2, 3 and 4."""
    args = v11_main_parse(["measure", "out"])
    ordered = common.measurement_order(measure_module.grid(args), measure_module.size_of,
                                       args.order_seed)  # fmt: skip
    groups = {}
    for _, fields in ordered:
        groups.setdefault(measure_module.size_of(fields), []).append(fields["model"])
    assert len(groups) == 5
    for models in groups.values():
        families = "".join("a" if m == "autoregressive" else "e" for m in models)
        assert families not in ("a" * 4 + "e" * 12, "e" * 12 + "a" * 4), families


def test_m6_measures_in_its_seeded_order_records_it_and_a_resumed_run_continues_it(
    tmp_path, monkeypatch
):
    """M6 and M7 in the order of the seed, each setting's timings not in a row, the seed in the
    invocation and each record's position; stopped after three settings, the same command
    continues the same order. The measuring process (`latency.measure`) runs here, in this
    process, so that its deadline can be replaced. A resume with another seed is refused."""
    out = tmp_path / "stage1"
    argv = ["latency", str(out), *TINY, "--device", "cpu", "--batches", "1", "--timings", "3",
            "--repeats", "1", "--characters", "2", "--knobs", "1", "--lengths", "2",
            "--generation-repeats", "1", "--steady-window", "2", "--steady-limit", "2",
            *NO_WAIT]  # fmt: skip
    platform = {"torch": torch.__version__, "device_type": "cpu", "gpu": None}
    for settings, complete in ((3, False), (100, True)):
        monkeypatch.setattr(latency, "Deadline", lambda hours, n=settings: CountedDeadline(n))
        args = v11_main_parse(argv)
        latency.check(args)
        common.begin(out, "latency", latency.__name__, argv, platform)
        assert latency.measure(args) is complete
    written = [json.loads(line) for name in (latency.LATENCY, latency.GENERATION)
               for line in (out / name).read_text().splitlines()]  # fmt: skip
    assert sorted(r["order"]["position"] for r in written) == list(range(8))
    assert {r["order"]["seed"] for r in written} == {common.ORDER_SEED}
    by_position = {r["order"]["position"]: r for r in written}
    timings = [(r["family"], r["knob"], r["batch"]) for _, r in sorted(by_position.items())
               if "timing" in r]  # fmt: skip
    assert any(a != b for a, b in itertools.pairwise(timings))
    assert not all(timings[i] == timings[i + 1] == timings[i + 2] for i in range(len(timings) - 2))
    invocations = json.loads((out / "command.json").read_text())["latency"]
    assert [i["order"] for i in invocations] == [{"seed": common.ORDER_SEED}] * 2
    assert schema.problems(out) == []
    with pytest.raises(ValueError, match="resume with the same --order-seed"):
        main([*argv, "--order-seed", "7"])


class CountedDeadline:
    """Time for `settings` settings, then none."""

    def __init__(self, settings):
        self.left = settings

    def remaining(self):
        self.left -= 1
        return 3600.0 if self.left >= 0 else 0.0


def test_m1_runs_its_heat_soak_before_the_first_setting_of_its_order(tmp_path, fake_child):
    out = tmp_path / "stage1"
    assert measure(out) == 0
    lines = (out / "timing.log").read_text().splitlines()
    first_setting = next(i for i, line in enumerate(lines) if line.split(" ")[2] == "start")
    assert all("heat soak" in line for line in lines[:first_setting])
    assert any("heat soak done" in line for line in lines[:first_setting])
    (invocation,) = json.loads((out / "command.json").read_text())["measure"]
    assert invocation["order"] == {"seed": common.ORDER_SEED}
    with pytest.raises(ValueError, match="resume with the same --order-seed"):
        measure(out, "--order-seed", "1")


def test_every_m6_timing_calls_its_workload_between_the_peak_reset_and_its_timed_calls(
    monkeypatch,
):
    """A timing of M6 on a fake CUDA device: its steady state, then the peak reset
    (`torch.cuda.empty_cache`, `reset_peak_memory_stats`), then one untimed call (`WARMUP`) and the
    timed calls, so that the first timed call does not fill the emptied cache. Before, the timed
    calls followed the reset at once (`warmup=0`), and the first of them allocated afresh."""
    from equipoise.metrics import latency as latency_metrics
    from equipoise.metrics.latency import Measure
    from test_memorization_latency import fake_cuda_memory

    calls = []
    fake_cuda_memory(monkeypatch, calls)
    cpu = latency_metrics.conditions(torch.device("cpu"), 1, 3, "torch.float32", 1.0)
    monkeypatch.setattr(latency_metrics, "conditions", lambda *args: cpu)
    monkeypatch.setattr(latency_metrics, "gpu_thermal", lambda device: None)
    monkeypatch.setattr(latency.machine, "thermal", lambda device: None)

    class Sampler:
        def generate(self, *args):
            calls.append("call")

    args = argparse.Namespace(steady_window=2, steady_threshold=10.0, steady_limit=2)
    result, steady = latency.timed(Sampler(), Measure.THROUGHPUT, torch.zeros(1, dtype=torch.long),
                                   1, 2, 1, 0, 3, torch.device("cuda"), args)  # fmt: skip
    assert steady["iterations"] == 2 and calls[:2] == ["call", "call"]
    reset = calls.index("empty_cache")
    assert calls[reset : reset + 2] == ["empty_cache", "reset_peak_memory_stats"]
    assert "empty_cache" not in calls[reset + 1 :]
    after_reset = calls[reset + 2 :].count("call")
    assert after_reset > result["repeats"]
    assert after_reset == result["repeats"] + result["warmup"]


def test_the_ebt_steps_optimizer_time_holds_the_replay_buffers_store(monkeypatch):
    """`Training.step`: the objective's work once per optimizer step (`complete`, the EBT's store
    of its rows in the replay buffer) is timed in the optimizer part, here a `complete` that takes
    0.2 s. Before, the clock stopped before it, so the optimizer part held none of it."""
    args = step.parse(["--dim", "8", "--depth", "1", "--seq", "8", "--batch", "2", "--model",
                       "ebt", "--steps", "2", "--device", "cpu", "--head-width", "4"])  # fmt: skip
    training = step.Training(args)
    original = training.objective.complete

    def slow(prepared, done):
        time.sleep(0.2)
        original(prepared, done)

    monkeypatch.setattr(training.objective, "complete", slow)
    timed = training.step()
    assert timed.optimizer >= 0.2 > timed.forward_backward


def gpu_record(key, median, uuid, start_mhz, end_mhz):
    """An M1 record on CUDA: its GPU's UUID and the SM clock at its start and end."""
    reading = {"temperature_celsius": 60, "sm_clock_mhz": None, "thermal_slowdown": False}
    thermal = {"start": {**reading, "sm_clock_mhz": start_mhz},
               "end": {**reading, "sm_clock_mhz": end_mhz}}  # fmt: skip
    return {"key": key, "forward_backward": {"median": median},
            "conditions": {"load_average": [1.0, 0.0, 0.0], "gpu_thermal": thermal,
                           "device_settings": {"type": "cuda", "gpu_uuid": uuid}}}  # fmt: skip


def test_compare_m1_names_two_gpus_in_one_critical_line_and_flags_a_falling_clock(tmp_path, capsys):
    """Two runs on GPUs of two UUIDs: one CRITICAL line names both, and the comparison completes
    (owner, 2027-01-01: reported, never refused). Each setting shows its SM clock at start and end,
    "↓" where it fell by more than 5% (`machine.CLOCK_DROP`). Before, neither was shown."""
    for name, uuid, end in (("a", "GPU-aaaa", 2300), ("b", "GPU-bbbb", 2500)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "hardware.jsonl").write_text(
            json.dumps(gpu_record("s1", 1.0, uuid, 2520, end)) + "\n")  # fmt: skip
    assert main(["compare-m1", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    printed = capsys.readouterr().out
    critical = [line for line in printed.splitlines() if line.startswith("CRITICAL")]
    assert critical == ["CRITICAL: timings on different GPUs: A GPU-aaaa; B GPU-bbbb"]
    assert "| 2520→2300 MHz ↓ | 2520→2500 MHz |" in printed
    assert printed.endswith("every setting within 10%: yes\n")
    (tmp_path / "b" / "hardware.jsonl").write_text(
        json.dumps(gpu_record("s1", 1.0, "GPU-aaaa", 2520, 2500)) + "\n")  # fmt: skip
    main(["compare-m1", str(tmp_path / "a"), str(tmp_path / "b")])
    assert "CRITICAL" not in capsys.readouterr().out


def m6_record(batch, timing, uuid, end_mhz):
    reading = {"temperature_celsius": 60, "sm_clock_mhz": 2520}
    measured = {
        "median_seconds": 1.0,
        "p90_seconds": 1.0,
        "conditions": {
            "device_settings": {"type": "cuda", "gpu_uuid": uuid},
            "gpu_thermal": {"start": reading, "end": {**reading, "sm_clock_mhz": end_mhz}},
        },
    }
    return {"dim": 8, "depth": 1, "family": "autoregressive", "knob": 1, "batch": batch,
            "timing": timing, "time_to_first_character": measured,
            "throughput": measured}  # fmt: skip


def test_m6s_report_names_two_gpus_in_one_critical_line_and_shows_the_largest_clock_fall():
    records = [m6_record(1, 0, "GPU-aaaa", 2500), m6_record(1, 1, "GPU-bbbb", 2200),
               m6_record(8, 0, "GPU-aaaa", 2500)]  # fmt: skip
    rows = latency.repeatability(records)
    assert [r["sm clock (largest fall)"] for r in rows] == ["2520→2200 MHz ↓", "2520→2500 MHz"]
    line = latency.different_gpus(records)
    assert line == "CRITICAL: timings on different GPUs: M6 GPU-aaaa, GPU-bbbb"
    result = {"repeatability": rows, "pricing": False, "different_gpus": line}
    lines = project.repeatability_lines(result)
    assert lines.count(line) == 1 and any("2520→2200 MHz ↓" in text for text in lines)
    assert latency.different_gpus(records[:1]) is None
