"""Budget rule of the text experiment (method.md section 18.7) and the measurements it needs.

usage: python -m tools.text_budget OUTPUT_DIR [--measure-command COMMAND]
       [--high-watermark-ratio 1.0] [--low-watermark-ratio 0.8] [--timeout 1800]

Applies items 1 to 4 of the budget rule of method.md section 18.7 (`decide`) and measures, one
setting per process, every setting the rule asks for until it can decide (`run_measurement`).

Outputs in OUTPUT_DIR: measurements.jsonl and oom.jsonl (appended to, so a second run resumes),
memory.json (the free memory, read once, and the time limit), timing.log and measure-stderr.log,
section-18.8.md (the measurement table and the application of the rule) and, if a setting fits,
choice.json. Exit 0 if a setting is chosen, 2 if nothing fits, 1 on any failure or usage error.
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from equipoise.experiments.cli import require_repository_root
from tools.measurement import (
    OUT_OF_MEMORY,
    OVER_TIME,
    TIMEOUT,
    DoesNotFit,
    child_environment,
    key,
    log,
    read_lines,
    run_measurement,
)

SIZES = [(384, 6), (256, 6), (128, 4)]
"""(width, depth), tried from the largest (item 2)."""
SETTINGS = [(256, 64), (256, 32), (128, 64), (128, 32)]
"""(sequence length, batch), tried in this order for each size (item 3)."""
LENGTHS = [1000, 2000, 5000]
STAGE_BUDGET = 8 * 3600
"""Wall-clock budget of v1.0 for each stage (the search; the final runs), in seconds, on one
Apple M5 Mac with 16 GB (method.md section 18.7). Later versions record their own budget."""
CONFIGS, FINALS, SAMPLE_STEPS = 4, 5, 500
"""Search configurations per model, final runs per model, characters per generated sample."""
MEMORY_FRACTION = 0.75
HIGH_WATERMARK_RATIO, LOW_WATERMARK_RATIO = "1.0", "0.8"
"""The MPS memory limits of v1.0's measurements (method.md section 18.7): with the high ratio
1.0, an allocation beyond the recommended working set raises an out of memory instead of
swapping."""
VALIDATIONS = 10
"""Validation evaluations per training run: one every `train_steps // VALIDATIONS` steps
(method.md section 18.7)."""
FINAL_EVALUATIONS = 2
"""Evaluations a final run adds to its validations: one on the test split and one on the
out-of-distribution text, each projected at the measured validation evaluation time."""

Record = dict[str, Any]
"""One measurement: the fields of `key` and the measured times, memory and parameter count."""


def spaced(number: int) -> str:
    """1 066 689 rather than 1,066,689, as in method.md."""
    return f"{number:,}".replace(",", " ")


def record_key(record: Record) -> str:
    return key(
        record["dim"],
        record["depth"],
        record["seq"],
        record["batch"],
        record["model"],
        record["layout"],
    )


def projection_seconds(baseline: Record, ebt: Record, length: int) -> tuple[float, float]:
    """Projected seconds of the search and of the final runs at training length `length`.

    The samples of seed 0 are one generation per model: SAMPLE_STEPS characters, both samples in
    one batch of 2 rows (`text_lm.generate`), the rows of the measured generation time. The
    baseline's time per character is its measured value if its record has one; otherwise the
    EBT's, an upper bound (one forward pass per character against the EBT's 4 forward and 4
    backward passes on the same rows)."""
    run_b = baseline["step_s"] * length + VALIDATIONS * baseline["validation_eval_s"]
    run_e = ebt["step_mean_s"] * length + VALIDATIONS * ebt["validation_eval_s"]
    search = CONFIGS * (run_b + run_e)
    ebt_character = ebt["generation_s_per_character"]
    baseline_character = baseline.get("generation_s_per_character", ebt_character)
    samples = SAMPLE_STEPS * ebt_character + SAMPLE_STEPS * baseline_character
    extra_b = FINAL_EVALUATIONS * baseline["validation_eval_s"]
    extra_e = FINAL_EVALUATIONS * ebt["validation_eval_s"]
    finals = FINALS * (run_b + run_e + extra_b + extra_e) + samples
    return search, finals


def projection(baseline: Record, ebt: Record, length: int) -> tuple[float, float]:
    """Projected hours of the search and of the final runs at training length `length`."""
    search, finals = projection_seconds(baseline, ebt, length)
    return search / 3600, finals / 3600


def failure_reason(failed: Mapping[str, str], name: str) -> str:
    """OUT_OF_MEMORY or OVER_TIME, the reason recorded for the key `name` in `failed`."""
    return failed[name]


def failure_text(reason: str) -> str:
    return "ran out of memory" if reason == OUT_OF_MEMORY else "exceeded the time limit"


@dataclass
class Decision:
    """Outcome of `decide`: `missing` is the next measurement needed, as the keyword arguments
    of `key`; otherwise `choice` is the chosen setting, or None if nothing fits."""

    limit_gib: float
    lines: list[str] = field(default_factory=list)
    choice: dict[str, Any] | None = None
    missing: dict[str, Any] | None = None


_MISSING = object()


class Lookup:
    """The measurements of a decision: a record, None for one that did not fit, or _MISSING
    (and the decision's `missing` set) for one not yet made."""

    def __init__(self, records: Mapping[str, Record], failed: Mapping[str, str], decision) -> None:
        self.records, self.failed, self.decision = records, failed, decision

    def __call__(self, **fields: Any) -> Record | object | None:
        name = key(**fields)
        if name in self.records:
            return self.records[name]
        if name in self.failed:
            return None
        self.decision.missing = fields
        return _MISSING

    def reason(self, **fields: Any) -> str:
        return failure_reason(self.failed, key(**fields))


def faster_layout(lookup: Lookup, setting: dict, label: str, lines: list[str]):
    """The EBT record of the faster layout of `setting` and the text of its step times;
    _MISSING if a measurement is missing; None (with its line) if the split layout failed."""
    split = lookup(**setting, model="ebt", layout="split")
    if split is _MISSING:
        return _MISSING
    if split is None:
        why = failure_text(lookup.reason(**setting, model="ebt", layout="split"))
        lines.append(f"- {label}: the EBT {why} (split layout).")
        return None
    full = lookup(**setting, model="ebt", layout="full")
    if full is _MISSING:
        return _MISSING
    layouts = [r for r in (split, full) if r is not None]
    ebt = min(layouts, key=lambda r: r["step_k4_s"])
    times = ", ".join(f"{r['layout']} {r['step_k4_s']:.3f} s" for r in layouts)
    if full is None:
        reason = lookup.reason(**setting, model="ebt", layout="full")
        times += ", full out of memory" if reason == OUT_OF_MEMORY else ", full over time"
    return ebt, times


def projected_fits(baseline: Record, ebt: Record) -> list[tuple[int, float, float, bool]]:
    """(T, search hours, final hours, whether both fit STAGE_BUDGET) for each length of LENGTHS."""
    fits = []
    for length in LENGTHS:
        search_s, finals_s = projection_seconds(baseline, ebt, length)
        fits.append(
            (
                length,
                search_s / 3600,
                finals_s / 3600,
                search_s <= STAGE_BUDGET and finals_s <= STAGE_BUDGET,
            )
        )
    return fits


def chosen_setting(setting: dict, ebt: Record, baseline: Record, fits: list) -> dict | None:
    """The choice of the longest T that fits, or None if none does."""
    good = [t for t, _, _, ok in fits if ok]
    if not good:
        return None
    length = max(good)
    search, finals = next((s, f) for t, s, f, _ in fits if t == length)
    return {
        "dim": setting["dim"],
        "depth": setting["depth"],
        "sequence_length": setting["seq"],
        "batch_size": setting["batch"],
        "layout": ebt["layout"],
        "train_steps": length,
        "validate_every": length // VALIDATIONS,
        "search_hours": search,
        "final_hours": finals,
        "ebt_parameters": ebt["parameters"],
        "baseline_parameters": baseline["parameters"],
    }


def decide(records: Mapping[str, Record], failed: Mapping[str, str], free_gib: float) -> Decision:
    """Apply items 1 to 4 of method.md section 18.7 to `records` (keyed by `key`) and to `failed`,
    the keys of the measurements that did not fit with their reason (`failure_reason`).

    Sizes are tried from the largest, and for each size the settings in the order of item 3. For
    each setting the EBT is measured in the split layout, then in the full layout, then the
    baseline; if the split layout does not fit, the setting fails without further measurements.
    A measurement over the time limit counts exactly as one out of memory. Memory: at most
    MEMORY_FRACTION of `free_gib`, the limit included. Time: at most STAGE_BUDGET seconds for the
    search and for the final runs, the limit included. The first size and setting that meet items
    2 and 4 are chosen. The result is the choice, "nothing fits" (choice None), or the next
    measurement the rule needs (`missing`)."""
    limit = MEMORY_FRACTION * free_gib
    decision = Decision(limit_gib=limit)
    lines = decision.lines
    lookup = Lookup(records, failed, decision)
    for dim, depth in SIZES:
        for seq, batch in SETTINGS:
            label = f"{dim} × {depth}, S {seq}, batch {batch}"
            setting = {"dim": dim, "depth": depth, "seq": seq, "batch": batch}
            found = faster_layout(lookup, setting, label, lines)
            if found is _MISSING:
                return decision
            if found is None:
                continue
            ebt, times = found
            if ebt["peak_driver_k4_gib"] > limit:
                lines.append(
                    f"- {label}: faster layout {ebt['layout']} (k = 4: {times}); "
                    f"{ebt['peak_driver_k4_gib']:.2f} GiB at k = 4, above {limit:.2f} GiB."
                )
                continue
            baseline = lookup(**setting, model="transformer", layout="split")
            if baseline is _MISSING:
                return decision
            if baseline is None:
                why = failure_text(lookup.reason(**setting, model="transformer", layout="split"))
                lines.append(f"- {label}: the baseline {why}.")
                continue
            fits = projected_fits(baseline, ebt)
            shown = "; ".join(
                f"T = {spaced(t)}: search {s:.2f} h, finals {f:.2f} h" for t, s, f, _ in fits
            )
            lines.append(
                f"- {label}: faster layout {ebt['layout']} (k = 4: {times}); "
                f"{ebt['peak_driver_k4_gib']:.2f} GiB at k = 4, within {limit:.2f} GiB; "
                f"mean EBT step {ebt['step_mean_s']:.3f} s, baseline "
                f"{baseline['step_s']:.3f} s; {shown}."
            )
            decision.choice = chosen_setting(setting, ebt, baseline, fits)
            if decision.choice is not None:
                return decision
            lines[-1] += f" T = {spaced(LENGTHS[0])} does not fit."
    return decision


def seconds(value: float) -> str:
    return spaced(int(value)) if value == int(value) else f"{value:g}"


def measurement_rows(records: Mapping[str, Record]) -> list[str]:
    """The table of every measurement, one row per record."""
    rows = [
        "| size | S | batch | model | layout | parameters | step k=2 (s) | step k=3 (s) | "
        "step k=4 (s) | step (s) | peak k=4 (GiB) | validation eval (s) | generation (s/char) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records.values():
        if r["model"] == "transformer":
            rows.append(
                f"| {r['dim']} × {r['depth']} | {r['seq']} | {r['batch']} | transformer | - "
                f"| {r['parameters']:,} | | | | {r['step_s']:.4f} | "
                f"{r['peak_driver_gib']:.2f} | {r['validation_eval_s']:.2f} | |"
            )
        else:
            rows.append(
                f"| {r['dim']} × {r['depth']} | {r['seq']} | {r['batch']} | EBT | "
                f"{r['layout']} | {r['parameters']:,} | {r['step_k2_s']:.4f} | "
                f"{r['step_k3_s']:.4f} | {r['step_k4_s']:.4f} | {r['step_mean_s']:.4f} | "
                f"{r['peak_driver_k4_gib']:.2f} | {r['validation_eval_s']:.2f} | "
                f"{r['generation_s_per_character']:.4f} |"
            )
    return rows


def procedure(memory: Mapping[str, Any], limit: float, timeout: str) -> str:
    """The paragraph that states the memory before the measurements and the procedure."""
    return (
        f"Measurement of the current model (sections 4.1 and 18.3, corrections 13.1 to 13.4), "
        f"{memory['date']}, no other training process running. Before the measurements: "
        f"`memory_pressure` reported {memory['free_percent']}% free, that is "
        f"{memory['free_gib']:.2f} GiB of {memory['total_gib']:.0f} GiB, so the memory limit is "
        f"{limit:.2f} GiB; load averages {memory['loadavg']}. Same procedure as above; the "
        "measurements follow the order of item 3 and stop at the first size and setting that "
        "meet items 2 and 4. A process that ran out of MPS memory, was killed by the system or "
        "was ended by a Metal out-of-memory abort is recorded as out of memory; one that ran "
        f"longer than {timeout} s is stopped and recorded as over the time limit. "
        "Measured and applied with `python -m tools.text_budget` "
        "(`tools/text_budget.py`, one process per setting with "
        "`tools/text_step_measurement.py`)."
    )


def failure_lines(failed: Mapping[str, str], timeout: str) -> list[str]:
    """The measurements that ran out of memory and those over the time limit."""
    memory_failures = sorted(n for n in failed if failure_reason(failed, n) == OUT_OF_MEMORY)
    time_failures = sorted(n for n in failed if failure_reason(failed, n) == OVER_TIME)
    lines = []
    if memory_failures:
        lines += ["Out of memory: " + "; ".join(memory_failures) + ".", ""]
    if time_failures:
        lines += [
            f"Over the time limit of {timeout} s: " + "; ".join(time_failures) + ".",
            "",
        ]
    return lines


def choice_lines(choice: dict | None) -> list[str]:
    """The chosen size and setting with its departures from Table D.2, or that none fits."""
    if not choice:
        return ["No size and setting meet items 2 and 4; the search does not start.", ""]
    departures = []
    if (choice["sequence_length"], choice["batch_size"]) != (256, 64):
        departures.append(
            f"S {choice['sequence_length']} and batch {choice['batch_size']} "
            "instead of S 256 and batch 64, forced by the rows above"
        )
    if (choice["dim"], choice["depth"]) != (384, 6):
        departures.append(
            "a size smaller than the authors' xxs (384 × 6), forced by the rows above"
        )
    return [
        f"Chosen: width {choice['dim']}, depth {choice['depth']} "
        f"({spaced(choice['ebt_parameters'])} EBT and "
        f"{spaced(choice['baseline_parameters'])} baseline parameters), "
        f"S = {choice['sequence_length']}, batch {choice['batch_size']}, "
        f"T = {spaced(choice['train_steps'])}, {choice['layout']} layout, validation every "
        f"{choice['validate_every']} steps; projected search {choice['search_hours']:.2f} h "
        f"and final runs {choice['final_hours']:.2f} h, each within the v1.0 budget of "
        f"{STAGE_BUDGET // 3600} h per stage.",
        "",
        "Departures from Table D.2: " + ("; ".join(departures) if departures else "none") + ".",
        "",
    ]


def section(
    memory: Mapping[str, Any],
    decision: Decision,
    records: Mapping[str, Record],
    failed: Mapping[str, str],
) -> str:
    """Text of the measurement for method.md section 18.8. The time limit of a measurement is
    memory["timeout_s"] (TIMEOUT if absent, as in the memory records before the limit was
    recorded); the date is memory["date"]."""
    timeout = seconds(memory.get("timeout_s", TIMEOUT))
    lines = [
        "",
        procedure(memory, decision.limit_gib, timeout),
        "",
        *measurement_rows(records),
        "",
        *failure_lines(failed, timeout),
        "Application of section 18.7 (item 3):",
        "",
        *decision.lines,
        "",
        *choice_lines(decision.choice),
    ]
    return "\n".join(lines)


def read_failed(path: Path) -> dict[str, str]:
    """Key and reason of every line of oom.jsonl; lines without a reason are out of memory."""
    return {r["key"]: r.get("reason", OUT_OF_MEMORY) for r in read_lines(path)}


def free_memory() -> dict[str, Any]:
    """Free memory from `memory_pressure` and `sysctl` (macOS), with the date and the load."""
    pressure = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    percent = int(re.search(r"free percentage: (\d+)%", pressure).group(1))
    total = int(
        subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
    )
    load = subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True, text=True).stdout
    total_gib = total / 2**30
    return {
        "date": time.strftime("%Y-%m-%d"),
        "free_percent": percent,
        "total_gib": total_gib,
        "free_gib": percent / 100 * total_gib,
        "loadavg": load.strip(),
    }


def measurement_environment(high_watermark_ratio: str, low_watermark_ratio: str) -> dict:
    """The environment of a measured process (`tools.measurement.child_environment`) with both
    MPS watermark ratios set together. ValueError if the low ratio exceeds the high one, which
    PyTorch refuses only when the process first allocates on MPS."""
    if not 0 <= float(low_watermark_ratio) <= float(high_watermark_ratio):
        raise ValueError(
            f"the low watermark ratio {low_watermark_ratio} must lie in [0, the high ratio "
            f"{high_watermark_ratio}]"
        )
    return dict(
        child_environment(),
        PYTORCH_MPS_HIGH_WATERMARK_RATIO=high_watermark_ratio,
        PYTORCH_MPS_LOW_WATERMARK_RATIO=low_watermark_ratio,
    )


class Parser(argparse.ArgumentParser):
    """Usage errors exit with 1: exit 2 means that nothing fits."""

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = Parser(description=__doc__.split("\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--measure-command",
        default=f"{shlex.quote(sys.executable)} -u -m tools.text_step_measurement --device mps",
        help="command that measures one setting (tools.text_step_measurement)",
    )
    parser.add_argument("--high-watermark-ratio", default=HIGH_WATERMARK_RATIO)
    parser.add_argument("--low-watermark-ratio", default=LOW_WATERMARK_RATIO)
    parser.add_argument("--timeout", type=float, default=TIMEOUT, help="seconds per measurement")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Read the free memory once, then measure what `decide` asks for until it decides."""
    args = parse(argv)
    require_repository_root()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    state = out / "memory.json"
    memory = json.loads(state.read_text()) if state.exists() else free_memory()
    memory["timeout_s"] = args.timeout
    state.write_text(json.dumps(memory))
    command = shlex.split(args.measure_command)
    env = measurement_environment(args.high_watermark_ratio, args.low_watermark_ratio)
    records = {record_key(r): r for r in read_lines(out / "measurements.jsonl")}
    failed: MutableMapping[str, str] = read_failed(out / "oom.jsonl")
    decision = decide(records, failed, memory["free_gib"])
    log(
        out,
        f"free memory {memory['free_gib']:.2f} GiB ({memory['free_percent']}%), "
        f"limit {decision.limit_gib:.2f} GiB, load {memory['loadavg']}",
    )
    measured = set()
    while decision.missing is not None:
        name = key(**decision.missing)
        if name in measured:
            log(out, f"FAILED the rule asked again for {name}, which was measured")
            return 1
        measured.add(name)
        try:
            record = run_measurement(out, command, env, decision.missing, args.timeout)
        except DoesNotFit as failure:
            failed[name] = failure.reason
        else:
            records[record_key(record)] = record
        decision = decide(records, failed, memory["free_gib"])
    (out / "section-18.8.md").write_text(section(memory, decision, records, failed))
    if decision.choice is None:
        log(out, "nothing fits")
        return 2
    (out / "choice.json").write_text(json.dumps(decision.choice, indent=1))
    log(out, f"CHOSEN {decision.choice}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
