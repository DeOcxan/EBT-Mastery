"""Discard the records of a Stage 1 subcommand (the timings measure and latency, M5's flops,
M12's metric-choice and the energy check) recorded in a Stage 1 directory, keeping the record of
its invocations (owner, 2026-11-30; flops and metric-choice added 2026-12-01, energy-check
2026-12-03).

usage: python -m tools.v11_budget discard D --subcommands measure latency flops metric-choice
       energy-check --reason TEXT --moved-to FOLDER

A timing measured on an unsettled machine, or a record of code that was corrected, cannot be
repaired, only discarded and made again. Its records (`OWN_RECORDS`) are first moved out of D by
hand, out of the repository, into a folder named FOLDER; this subcommand then refuses if any of
them is still in D, and otherwise marks every invocation of each named subcommand in
D/command.json as discarded, with the reason, that the records went out of the repository into
FOLDER (`moved_out`), and the start time of this discard's own invocation, which command.json
records beside the others. FOLDER is a name, never a path, so that no record names a location
on a machine. Nothing is removed from command.json: the history stays whole, each discarded
invocation marked. The schema check (`schema.py`) then refuses any record of a discarded
subcommand in D.
"""

import argparse

from equipoise.results import read_json, write_json
from tools.v11_budget.common import COMMANDS

OWN_RECORDS = {
    "measure": ("hardware.jsonl", "oom.jsonl", "memory.json", "timing.log", "measure-stderr.log"),
    "latency": ("latency.jsonl", "generation.jsonl"),
    "flops": ("flops.jsonl", "flops.md"),
    "metric-choice": ("metric_choice.json", "metric_choice.md"),
    "energy-check": ("energy_check.json",),
}
"""The files each subcommand that can be discarded writes in its directory."""


def moved_out(folder: str) -> str:
    """Where a discard's records went, as the record says it: out of the repository, into the
    folder named `folder`; never a path."""
    return f"outside the repository, folder {folder}"


def check(args: argparse.Namespace) -> None:
    """ValueError, before this invocation is recorded, unless every named subcommand has an
    invocation in D and none of its records is still in D."""
    if "/" in args.moved_to or "\\" in args.moved_to:
        raise ValueError(
            f"--moved-to takes the name of the folder, not a path: {args.moved_to!r}; a record "
            "names no location on a machine"
        )
    path = args.output / COMMANDS
    recorded = read_json(path) if path.exists() else {}
    for subcommand in args.subcommands:
        if not recorded.get(subcommand):
            raise ValueError(f"{path}: no invocation of {subcommand} to discard")
        left = [name for name in OWN_RECORDS[subcommand] if (args.output / name).exists()]
        if left:
            raise ValueError(
                f"{args.output}: move {', '.join(left)} to {args.moved_to} first; "
                "a discarded timing leaves no record in its directory"
            )


def run(args: argparse.Namespace) -> bool:
    path = args.output / COMMANDS
    recorded = read_json(path)
    by = recorded["discard"][-1]["started"]  # this invocation, recorded by `begin`
    for subcommand in args.subcommands:
        for invocation in recorded[subcommand]:
            invocation.setdefault(
                "discarded", {"reason": args.reason, "moved_to": moved_out(args.moved_to), "by": by}
            )
    write_json(path, recorded)
    print(f"discarded every invocation of {', '.join(args.subcommands)} in {path}")
    return True


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--subcommands", nargs="+", required=True, choices=sorted(OWN_RECORDS))
    parser.add_argument("--reason", required=True)
    parser.add_argument(
        "--moved-to",
        required=True,
        help="the name of the folder outside the repository the records were moved to, not a path",
    )
