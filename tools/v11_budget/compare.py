"""Compare two M1 runs setting by setting (owner, 2026-11-30).

usage: python -m tools.v11_budget compare-m1 A B

A and B are two M1 directories (hardware.jsonl, oom.jsonl), for example a unit's D and its repeat
outside the repository. Per setting: the ratio B / A of the forward-backward medians, the
1-minute load average each was measured at, the thermal state at the start and end of each (the
GPU's temperature in °C, marked "!" under a thermal slowdown; "?" where it could not be read, "—"
in a record without it), the SM clock at the start and end of each, marked "↓" where it fell by
more than `machine.CLOCK_DROP` (on a GeForce GPU the clock shows heat before any slowdown flag;
2027-01-01), and whether each reached its steady state (owner, 2026-12-02), and whether the ratio
lies within 10%; then whether every setting agrees. A CRITICAL line first names the GPUs when the
two runs' timings ran on more than one (`machine.different_gpus`; owner, 2027-01-01): the
comparison goes on. M1 counts as repeatable when
every setting of either run was measured in both with its ratio within 10% (1 / 1.1 to 1.1, the C6
floor of `latency.repeatability`), or ran out of memory in both. It reads only; it writes nothing.
"""

import math
from pathlib import Path

from tools.v11_budget import machine
from tools.v11_budget.common import read_lines

TOLERANCE = 1.1
"""Two medians agree when their ratio lies within [1 / TOLERANCE, TOLERANCE]."""


def within(ratio: float) -> bool:
    return abs(math.log(ratio)) <= math.log(TOLERANCE)


def thermal(record: dict | None) -> str | None:
    """The thermal state at the start and end of a setting, as "start→end": the GPU's
    temperatures in °C, each marked "!" under a thermal slowdown. None for no record or a record
    without NVML's reading."""
    conditions = (record or {}).get("conditions") or {}
    if conditions.get("gpu_thermal") is None:
        return None
    shown = []
    for edge in ("start", "end"):
        reading = conditions["gpu_thermal"][edge]
        degrees = reading["temperature_celsius"]
        mark = "!" if reading["thermal_slowdown"] else ""
        shown.append("?" if degrees is None else f"{degrees}{mark}")
    return "→".join(shown) + " °C"


def compare_m1(first: Path, second: Path) -> dict:
    """Per setting of either run, in the order of the first: the two medians and loads, the
    ratio and whether it lies within 10%, or the status of a setting not measured in both; and
    whether every setting agrees."""
    runs = []
    for directory in (first, second):
        measured = {r["key"]: r for r in read_lines(directory / "hardware.jsonl")}
        failed = {r["key"]: r["reason"] for r in read_lines(directory / "oom.jsonl")}
        runs.append((measured, failed))
    keys = list(dict.fromkeys(k for measured, failed in runs for k in [*measured, *failed]))
    rows = []
    for key in keys:
        row = {"key": key}
        status = []
        for (measured, failed), side in zip(runs, ("first", "second"), strict=True):
            record = measured.get(key)
            row[f"{side}_median"] = record["forward_backward"]["median"] if record else None
            row[f"{side}_load"] = record["conditions"]["load_average"][0] if record else None
            row[f"{side}_thermal"] = thermal(record)
            row[f"{side}_clock"] = machine.clock_label(
                ((record or {}).get("conditions") or {}).get(machine.THERMAL_KEY)
            )
            row[f"{side}_steady"] = (record.get("steady_state") or {}).get("steady") if record \
                else None  # fmt: skip
            status.append("measured" if record else failed.get(key, "missing"))
        row["status"] = status
        if status == ["measured", "measured"]:
            row["ratio"] = row["second_median"] / row["first_median"]
            row["within"] = within(row["ratio"])
        else:
            row["ratio"] = None
            row["within"] = status[0] == status[1] and status[0] != "missing"
        rows.append(row)
    uuids = {side: {u for r in measured.values() if (u := machine.gpu_uuid(r["conditions"]))}
             for (measured, _), side in zip(runs, ("A", "B"), strict=True)}  # fmt: skip
    return {"rows": rows, "repeatable": bool(rows) and all(r["within"] for r in rows),
            "different_gpus": machine.different_gpus(uuids)}  # fmt: skip


def text(result: dict, first: Path, second: Path) -> str:
    def number(value, form):
        return "—" if value is None else format(value, form)

    def flag(value):
        return "—" if value is None else ("yes" if value else "no")

    lines = [
        *([result["different_gpus"]] if result["different_gpus"] else []),
        f"A: {first}",
        f"B: {second}",
        "| setting | A median (s) | B median (s) | B / A | A load | B load | A thermal | "
        "B thermal | A SM clock | B SM clock | A steady | B steady | within 10% |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        ratio = (
            number(row["ratio"], ".3f") if row["ratio"] is not None else " / ".join(row["status"])
        )
        lines.append(
            f"| {row['key']} | {number(row['first_median'], '.4f')} | "
            f"{number(row['second_median'], '.4f')} | {ratio} | "
            f"{number(row['first_load'], '.2f')} | {number(row['second_load'], '.2f')} | "
            f"{row['first_thermal'] or '—'} | {row['second_thermal'] or '—'} | "
            f"{row['first_clock'] or '—'} | {row['second_clock'] or '—'} | "
            f"{flag(row['first_steady'])} | {flag(row['second_steady'])} | "
            f"{'yes' if row['within'] else 'no'} |"
        )
    ratios = [r["ratio"] for r in result["rows"] if r["ratio"] is not None]
    if ratios:
        ordered = sorted(ratios)
        middle = len(ordered) // 2
        median = (
            ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
        )
        lines.append(
            f"{len(ratios)} settings measured in both: median ratio {median:.3f}, "
            f"from {ordered[0]:.3f} to {ordered[-1]:.3f}"
        )
    verdict = "yes" if result["repeatable"] else "no"
    lines.append(f"every setting within 10%: {verdict}")
    return "\n".join(lines) + "\n"


def main(first: Path, second: Path) -> int:
    print(text(compare_m1(first, second), first, second), end="")
    return 0
