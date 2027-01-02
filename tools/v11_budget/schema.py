"""The schema of every recorded Stage 1 measurement, and the check of a measurement directory
(tests/test_published_reports.py checks every results/v1.1-stage1/<date>/ with it).

A recorded measurement cannot be regenerated: each of its records must hold exactly its fields,
and every invocation of one subcommand in command.json that is not discarded must carry one code
fingerprint, the stamp of the code that wrote the directory (`common.check_unmixed` refuses
another before any work; owner, 2026-12-03); a subcommand of `SELF_STAMPED`, whose record also
carries its own fingerprint, must have its record written by the code of its last invocation that
is not discarded. The reports regenerated from them
(projection.md, flops.md, pilot.md) are compared byte for byte instead.

An invocation of a timing subcommand (measure, latency) may carry the record of its wait for a
settled machine (`settle`); an invocation of a subcommand whose records were discarded (the
timing subcommands, M5's flops, M12's metric-choice and the energy check, `DISCARDABLE`) carries
`discarded` (`discard.py`): then every earlier invocation of it is discarded too, none of its
records is left in the directory, and the one-fingerprint rule holds for the invocations that are
not discarded (owner, 2026-11-30; flops 2026-12-01; energy-check 2026-12-03). An invocation of
`measure` may carry the record of its heat soak (`heat_soak`). Every timed record of M1, M6 and
M7 holds its steady state (`STEADY`) and NVML's thermal reading at its start and end in its
conditions (`THERMAL`, each reading `GPU_READING`; owner, 2026-12-02; CUDA only from 2026-12-31).
The energy check (`energy_check.py`, item 23) waits for a settled machine as the timing
subcommands do and writes energy_check.json once (owner, 2026-12-02).
"""

import json
from pathlib import Path

from equipoise.runtime import nvml
from tools.v11_budget.discard import OWN_RECORDS
from tools.v11_budget.energy_check import PHASES
from tools.v11_budget.machine import THERMAL_KEY

LINES = {
    "hardware.jsonl": {
        "key", "family", "dim", "depth", "seq", "micro_batch", "steps", "rows",
        "flops_per_micro_batch", "forward_backward", "optimizer", "evaluation", "steady_state",
        "evaluation_warmup", "largest_memory_bytes", "memory_source", "conditions", "finite",
        "order",
    },
    "oom.jsonl": {"key", "exit", "reason"},
    "latency.jsonl": {
        "key", "dim", "depth", "family", "knob", "batch", "timing", "time_to_first_character",
        "throughput", "steady_state", "order",
    },
    "generation.jsonl": {
        "key", "dim", "depth", "family", "knob", "temperature", "characters",
        "seconds_per_character", "generation_flops_per_character",
        "uncached_flops_per_character", "conditions", "steady_state", "order",
    },
    "flops.jsonl": {
        "setting", "family", "dim", "depth", "seq", "kind", "steps", "replay", "rows",
        "analytic", "measured", "equal", "paper_convention",
    },
}  # fmt: skip
"""The fields of each line of each JSON-lines record."""
LINE_ALTERNATIVES = {"oom.jsonl": [{"key", "exit", "reason", "message"}]}
"""Other field sets a line may hold: an out of memory of M1 with its message, from 2026-12-03
(`tools.measurement.run_measurement`, `with_message`)."""
DOCUMENTS = {
    "memory.json": {"date", "device", "gpu_memory", "loadavg", "timeout_seconds"},
    "span_index.json": {
        "characters", "symbols", "seed", "span", "build_seconds", "index_bytes",
        "peak_rss_before_bytes", "peak_rss_after_bytes", "lookup_windows", "lookup_found",
        "lookup_seconds", "conditions",
    },
    "prefixes.json": {
        "reference_characters", "slices", "buckets", "ngram", "seed", "data_sha256", "measured",
    },
    "metric_choice.json": {
        "command", "sample_length", "sample_count", "repeats", "seed", "ngram_orders",
        "markov_orders", "judge_orders", "compressor", "data_sha256", "characters",
        "repeat_values", "judge", "judge_choice", "code_fingerprint", "floor_draws",
        "floor_ngram_order", "floor_values", "floor_inputs",
    },
    "energy_check.json": {
        "device", "phases_seconds", "interval_seconds", "dry", "gpu_reason", "workload",
        "workload_log", "intervals", "phases", "checks", "counter_check", "verdict",
    },
}  # fmt: skip
"""The top-level fields of each JSON record: memory.json is `machine.memory_record`'s. The macOS
memory.json of Stage 1's Mac timings (free_percent, the watermark ratios) was archived with them
on 2026-12-03 and is no longer read (owner, 2026-12-31)."""
ENERGY_INTERVAL = {"index", "phase", "start_seconds", "seconds", "gpu", THERMAL_KEY}
"""One 30-s interval of energy_check.json (`energy_check.Recorder.close`)."""
GPU_WINDOW = {"gpu_mj", "reason"}
"""A window of the GPU's energy (`tools.energy.GpuEnergy.end`)."""
ENERGY_CHECKS = {
    "load_above_idle": [{"passed", "reason"}, {"passed", "gpu_load_mw", "gpu_idle_mw", "reason"}],
    "counter_consistent": [{"passed", "reason"}, {"passed", "ratio", "tolerance", "reason"}],
}
"""The checks of energy_check.json (`energy_check.checks`), each failed without its numbers or
judged with them."""
COUNTER_CHECK = {
    "polls", "poll_seconds", "tolerance", "counter_mj", "integrated_power_mj", "ratio",
    "counter_consistent", "reason",
}  # fmt: skip
"""The check of the energy counter against the power (`tools.energy.counter_check`); null on the
CPU. From 2027-01-01 without the counter's update period (method.md section 26.11)."""


def energy_check_fields(record: dict) -> list[str]:
    """Every field inside energy_check.json that differs from the current code's: its phases,
    intervals, checks, counter check and workload (the heat soak's record, `HEAT_SOAK`), so that a
    record of changed code never passes as current (2027-01-01)."""
    found = []
    if set(record["phases_seconds"]) != set(PHASES) or set(record["phases"]) != set(PHASES):
        found.append("phases_seconds or phases: not the three phases")
    if any(set(phase) != {"gpu_mw"} for phase in record["phases"].values()):
        found.append("phases: a phase with other fields than gpu_mw")
    for index, interval in enumerate(record["intervals"]):
        if (
            set(interval) != ENERGY_INTERVAL
            or set(interval["gpu"]) != GPU_WINDOW
            or set(interval[THERMAL_KEY]) != GPU_READING
        ):
            found.append(f"intervals[{index}]: fields differ")
    if set(record["checks"]) != set(ENERGY_CHECKS) or any(
        set(record["checks"][name]) not in shapes for name, shapes in ENERGY_CHECKS.items()
    ):
        found.append("checks: fields differ")
    counter = record["counter_check"]
    if counter is not None and set(counter) != COUNTER_CHECK:
        found.append(f"counter_check: fields {sorted(set(counter) ^ COUNTER_CHECK)} differ")
    if set(record["workload"]) != HEAT_SOAK:
        found.append("workload: fields differ from the heat soak's record")
    return found


INVOCATION = {"argv", "version", "started", "code_fingerprint"}
PLATFORM = {"torch", "device_type", "gpu"}
"""The platform an invocation ran on (`machine.invocation_platform`), recorded from 2026-12-03;
earlier invocations do not carry it."""
SETTLE = {"load_threshold", "limit_minutes", "waited_seconds", "load_at_start", "settled"}
"""The record of a timing subcommand's wait for a settled machine (`common.settle`)."""
GPU_SETTLE = {
    "utilization_threshold", "limit_minutes", "waited_seconds", "utilization_at_start",
    "compute_processes_at_start", "compute_processes_reason", "reason", "load_at_start",
    "settled",
}  # fmt: skip
"""The record of the wait for an idle GPU on CUDA (`common.settle_gpu`)."""
HEAT_SOAK = {
    "setting", "not_fitting", "window_seconds", "minimum_windows", "maximum_windows",
    "tolerance", "windows", "plateau", "seconds", "dry",
}  # fmt: skip
"""The record of M1's heat soak (`heat_soak.soak`), in a `measure` invocation."""
STEADY = {"window", "threshold", "limit", "iterations", "seconds", "cov", "steady"}
"""The record of a setting's steady state (`tools.measurement.steady_state`)."""
THERMAL = {"start", "end"}
"""A timing's thermal readings, at its start and end."""
GPU_READING = {*nvml.THERMAL_FIELDS, "unread", "reason"}
"""NVML's thermal reading of a GPU on CUDA (`equipoise.runtime.nvml.thermal`): its fields,
`throttled` among them, those it could not read (`unread`) and the reason it could read none."""
ORDER, ORDERED = {"seed"}, {"measure", "latency"}
"""The seed of the order of an invocation of a timing subcommand that measures settings
(`common.record_order`), recorded from 2027-01-01."""
DISCARDED = {"reason", "moved_to", "by"}
"""The mark of a discarded invocation (`discard.py`)."""
TIMED = {"measure", "latency", "energy-check"}
"""The subcommands that wait for a settled machine: the timing subcommands and the energy
check."""
DISCARDABLE = set(OWN_RECORDS)
"""The subcommands whose records can be discarded (`discard.py`)."""
UNRECORDED = {"discard"}
"""Subcommands that write no record, only marks in command.json: the one-fingerprint rule, which
keeps a directory's records of one code, does not concern them, so a later discard by newer code
is accepted (2026-12-01)."""
SELF_STAMPED = {"metric-choice": "metric_choice.json"}
"""Subcommands whose record carries the fingerprint of the code that wrote it: it must be that of
the last invocation that is not discarded, beside the one fingerprint over those invocations."""
LOCAL = "*.log"
"""The logs of the measurements' processes (`timing.log`, `measure-stderr.log`): local
diagnostics, ignored by git (.gitignore) and never published records; they can hold the paths of
the machine they ran on. No check reads them (owner, 2026-12-03)."""
TEXTS = {"energy.md": None, "w1.txt": "passed"}
"""Hand-written or captured records: each must be non-empty, and hold its word if one is
given."""


def timed_parts(name: str, record: dict) -> list[tuple[dict, dict]]:
    """The (steady state, conditions) of each timed part of a record of M1, M6 or M7."""
    if name == "hardware.jsonl":
        return [(record["steady_state"], record["conditions"])]
    if name == "latency.jsonl":
        kinds = ("time_to_first_character", "throughput")
        if set(record["steady_state"]) != set(kinds):
            return [({}, {})]
        return [(record["steady_state"][k], record[k]["conditions"]) for k in kinds]
    if name == "generation.jsonl":
        batches = set(record["seconds_per_character"])
        if set(record["steady_state"]) != batches or set(record["conditions"]) != batches:
            return [({}, {})]
        return [(record["steady_state"][b], record["conditions"][b]) for b in sorted(batches)]
    return []


def device_type(conditions: dict) -> str | None:
    """The device type a timing ran on: `conditions.device_settings.type`
    (`runtime.device.device_settings`), None where the record lacks it."""
    settings = conditions.get("device_settings")
    return settings.get("type") if isinstance(settings, dict) else None


def timing_holds(name: str, record: dict) -> bool:
    """Every timed part of a record holds its steady state and its thermal readings at its start
    and end, each with NVML's fields (`GPU_READING`), under `machine.THERMAL_KEY`, the one key of
    its conditions that names a thermal reading: a timing with another, such as the macOS
    `thermal_pressure` of the archived Mac timings, alone or beside it, is refused (owner,
    2026-12-31: v1.1 on CUDA only)."""
    for steady, conditions in timed_parts(name, record):
        if [key for key in conditions if "thermal" in key] != [THERMAL_KEY]:
            return False
        levels = conditions[THERMAL_KEY]
        if (
            set(steady) != STEADY
            or not isinstance(levels, dict)
            or set(levels) != THERMAL
            or any(set(levels[edge]) != GPU_READING for edge in THERMAL)
        ):
            return False
    return True


def problems(directory: Path) -> list[str]:
    """Every way the recorded measurements of `directory` break their schema or their stamp."""
    found, devices = [], set()
    for name, fields in LINES.items():
        path = directory / name
        if path.exists():
            for number, line in enumerate(path.read_text().splitlines(), 1):
                record = json.loads(line)
                keys = set(record)
                allowed = [fields, *LINE_ALTERNATIVES.get(name, ())]
                if keys not in allowed:
                    closest = min(allowed, key=lambda given: len(keys ^ given))
                    found.append(f"{path}:{number}: fields {sorted(keys ^ closest)} differ")
                elif not timing_holds(name, record):
                    found.append(f"{path}:{number}: a steady state or thermal level of other "
                                 "fields")  # fmt: skip
                else:
                    devices |= {device_type(conditions) for _, conditions in
                                timed_parts(name, record)}  # fmt: skip
    if len(devices) > 1:
        found.append(f"{directory}: timings of more than one device type "
                     f"({sorted(devices, key=str)}); results are not guaranteed reproducible "
                     "across platforms")  # fmt: skip
    for name, fields in DOCUMENTS.items():
        path = directory / name
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        if set(record) != fields:
            found.append(f"{path}: the fields differ from {sorted(fields)}")
        elif name == "energy_check.json":
            found += [f"{path}: {problem}" for problem in energy_check_fields(record)]
    for name, word in TEXTS.items():
        path = directory / name
        if path.exists():
            text = path.read_text()
            if not text.strip() or (word is not None and word not in text):
                found.append(f"{path}: empty, or without {word!r}")
    path = directory / "command.json"
    if path.exists():
        for subcommand, invocations in json.loads(path.read_text()).items():
            if any(not invocation_holds(subcommand, i) for i in invocations):
                found.append(f"{path}: an invocation of {subcommand} has other fields")
                continue
            discarded = ["discarded" in i for i in invocations]
            if discarded != sorted(discarded, reverse=True):
                found.append(f"{path}: a discarded {subcommand} follows one that is not")
            live = [i for i in invocations if "discarded" not in i]
            if subcommand in DISCARDABLE and not live:
                left = [n for n in OWN_RECORDS[subcommand] if (directory / n).exists()]
                if left:
                    found.append(f"{directory}: {', '.join(left)} of a discarded {subcommand}")
            if subcommand in SELF_STAMPED and live:
                record = directory / SELF_STAMPED[subcommand]
                stamp = (
                    json.loads(record.read_text()).get("code_fingerprint")
                    if (record.exists())
                    else None
                )
                if stamp != live[-1]["code_fingerprint"]:
                    found.append(f"{record}: not written by the code of the last {subcommand}")
            if subcommand not in UNRECORDED and len({i["code_fingerprint"] for i in live}) > 1:
                found.append(f"{path}: {subcommand} was run by more than one code fingerprint")
    return found


def invocation_holds(subcommand: str, invocation: dict) -> bool:
    """The fields of one invocation in command.json: INVOCATION, the record of its wait for a
    timing subcommand, of its heat soak for `measure`, and the mark of its discarding for one
    that can be discarded, each with its own fields."""
    optional = {"platform": PLATFORM}
    optional |= {"settle": SETTLE} if subcommand in TIMED else {}
    if subcommand in TIMED and set(invocation.get("settle", SETTLE)) == GPU_SETTLE:
        optional["settle"] = GPU_SETTLE
    optional |= {"heat_soak": HEAT_SOAK} if subcommand == "measure" else {}
    optional |= {"order": ORDER} if subcommand in ORDERED else {}
    optional |= {"discarded": DISCARDED} if subcommand in DISCARDABLE else {}
    extra = set(invocation) - INVOCATION
    return (
        set(invocation) >= INVOCATION
        and extra <= set(optional)
        and all(set(invocation[name]) == optional[name] for name in extra)
    )
