"""Format the list-fixing pilot's pooled outputs (M2 with M3 and M4) into a table.

usage: python -m tools.pilot OUTPUT_DIR

Reads OUTPUT_DIR/pilot.json, which the `pilot` stage of `text8_pilot` writes (`PilotReport`; a
missing or an extra field is refused), and writes OUTPUT_DIR/pilot.md: the run set, per metric
the blinded pooled standard deviation, the late-curve noise per curve kind and window, the
pooled quality-entropy curve, the parameter counts, and the archive's SHA-256 with the code
fingerprint, that of the training code its tuned choices come from, the script's SHA-256 and the
protocol values. It computes nothing.

It never opens the archive or the sealed working directory: it refuses an OUTPUT_DIR that
holds an archive (*.tar) or lies inside a sealed working directory (`sealed_ancestor`), so that
no path to the per-run results passes through it (design.md section 4.9, item 28).
"""

import argparse
import sys
from pathlib import Path

from equipoise.experiments.pilot import RUN_FILE
from equipoise.experiments.records_pilot import PilotReport
from equipoise.experiments.records_v11 import read_record
from equipoise.runtime.files import write_atomically
from tools.report_common import DISPLAY_NAMES, number


def sealed_ancestor(path: Path) -> Path | None:
    """The sealed working directory that `path` lies in, if any: an ancestor (or `path` itself)
    holding runs/<run>/pilot_run.json."""
    resolved = path.resolve()
    for directory in (resolved, *resolved.parents):
        if (directory / "runs").is_dir() and any((directory / "runs").glob(f"*/{RUN_FILE}")):
            return directory
    return None


def check_outside_sealed(path: Path) -> None:
    """ValueError if `path` lies inside a sealed working directory of the pilot."""
    sealed = sealed_ancestor(path)
    if sealed is not None:
        raise ValueError(
            f"{path} lies inside the pilot's sealed working directory {sealed}, which is not "
            "opened before the confirmatory analysis (design.md section 4.9, item 28)"
        )


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def name(key: str) -> str:
    return DISPLAY_NAMES.get(key, key)


def markdown(report: PilotReport) -> str:
    """pilot.md of `report`."""
    lines = [
        "# The list-fixing pilot (design.md section 4.9, item 28)",
        "",
        f"Runs: {number(report.runs, 'count')}; families: "
        f"{', '.join(name(f) for f in report.families)}; seeds: "
        f"{', '.join(str(s) for s in report.seeds)}. Every number is pooled over every run of "
        "both families, without labels.",
        "",
        "## Blinded pooled standard deviation per metric (M2)",
        "",
        *table(
            ["metric", "pooled SD", "runs"],
            [
                [name(m), number(v["pooled_sd"], "metric"), number(v["runs"], "count")]
                for m, v in sorted(report.metrics.items())
            ],
        ),
        "",
        "## Late-curve noise (M3)",
        "",
        *table(
            ["curve", "window", "pooled SD", "runs"],
            [
                [
                    kind,
                    number(item["window"], "fraction"),
                    number(item["pooled_sd"], "metric"),
                    number(item["runs"], "count"),
                ]
                for kind, items in sorted(report.late_curve_noise.items())
                for item in items
            ],
        ),
        "",
        "## Quality-entropy curve (M4): mean and pooled SD per temperature",
        "",
    ]
    quantities = sorted(q for q in report.entropy_curve[0] if q != "temperature")
    lines += table(
        [
            "temperature",
            *(f"{name(q)} mean" for q in quantities),
            *(f"{name(q)} pooled SD" for q in quantities),
        ],
        [
            [
                number(point["temperature"], "fraction"),
                *(number(point[q]["mean"], "metric") for q in quantities),
                *(number(point[q]["pooled_sd"], "metric") for q in quantities),
            ]
            for point in report.entropy_curve
        ],
    )
    lines += [
        "",
        "## Parameters (design.md section 4.1)",
        "",
        *table(
            ["count", "value"],
            [
                [key, number(value, "metric" if key == "ratio" else "count")]
                for key, value in sorted(report.parameters.items())
            ],
        ),
        "",
        "## Provenance",
        "",
        f"- archive SHA-256: {report.archive_sha256} ({number(report.archive_bytes, 'count')} "
        "bytes); the archive is not opened until the confirmatory analysis",
        f"- code fingerprint of text8_pilot: {report.code_fingerprint}",
        f"- code fingerprint of the training code (text8_lm): {report.training_fingerprint}",
        f"- SHA-256 of text8_pilot.py: {report.script_sha256}",
        f"- data SHA-256: {report.data_sha256}",
        f"- protocol data files: {report.protocol_sha256}",
        "",
    ]
    return "\n".join(lines)


def format_pilot(directory: Path) -> Path:
    """Write directory/pilot.md from directory/pilot.json; its path. ValueError for a
    directory holding an archive or inside a sealed working directory."""
    archives = sorted(directory.glob("*.tar"))
    if archives:
        raise ValueError(
            f"{directory} holds an archive ({archives[0].name}); give the directory "
            "of pilot.json alone"
        )
    check_outside_sealed(directory)
    report = read_record(directory / "pilot.json", PilotReport)
    path = directory / "pilot.md"
    write_atomically(path, lambda file: file.write(markdown(report).encode()))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="the directory of pilot.json")
    args = parser.parse_args(argv)
    try:
        print(format_pilot(args.output))
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
