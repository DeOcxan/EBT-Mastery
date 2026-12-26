"""The command line of the Stage 1 measurements: python -m tools.v11_budget SUBCOMMAND OUTPUT_DIR.

Exit 0 when the subcommand is complete, 3 when --max-hours stopped it at a resumable point (the
same command continues it), 1 on an error, as the v1.1 stages do; 4 when `energy-check` is
complete and its verdict is "failed" (`energy_check.VerdictFailed`: the record is written and
kept, and the same command reports it again with the same exit). --max-hours takes hours as a
fraction; 0 or less exits 3 at once, before any setting starts. `compare-m1 A B` compares two M1
runs and only prints (`compare.py`): it records no invocation and writes nothing.
"""

import argparse
import sys
from pathlib import Path

from tools.v11_budget import (
    compare,
    discard,
    energy_check,
    flops,
    latency,
    machine,
    measure,
    metric_choice,
    prefixes,
    project,
    span_index,
)
from tools.v11_budget.common import begin, check_dry_run

SUBCOMMANDS = {
    "measure": measure,
    "project": project,
    "flops": flops,
    "latency": latency,
    "span-index": span_index,
    "prefixes": prefixes,
    "metric-choice": metric_choice,
    "discard": discard,
    "energy-check": energy_check,
}
COMPARE_M1 = "compare-m1"
COMPLETE, STOPPED, VERDICT_FAILED = 0, 3, 4


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m tools.v11_budget")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, module in SUBCOMMANDS.items():
        sub = commands.add_parser(name, help=module.__doc__.splitlines()[0])
        sub.add_argument("output", type=Path, help="results/v1.1-stage1/<date of the first unit>/")
        sub.add_argument("--max-hours", type=float, default=None)
        module.add_arguments(sub)
    sub = commands.add_parser(COMPARE_M1, help=compare.__doc__.splitlines()[0])
    sub.add_argument("first", type=Path, help="an M1 directory")
    sub.add_argument("second", type=Path, help="another M1 directory, the repeat")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = parse(argv)
    if args.command == COMPARE_M1:
        return compare.main(args.first, args.second)
    if args.max_hours is not None and args.max_hours <= 0:
        print(f"{args.command}: no time given (--max-hours {args.max_hours}); no setting started")
        return STOPPED
    module = SUBCOMMANDS[args.command]
    check_dry_run(args)  # refused before the invocation is recorded
    if hasattr(module, "check"):
        module.check(args)
    platform = machine.invocation_platform(getattr(args, "device", "cpu"))
    begin(args.output, args.command, module.__name__, argv, platform)
    args.argv = argv  # the invocation, for a record that names the command that wrote it
    try:
        complete = module.run(args)
    except energy_check.VerdictFailed as failed:
        print(f"{args.command}: {failed}")
        return VERDICT_FAILED
    if not complete:
        print(f"{args.command}: stopped at a resumable point; run the same command to continue")
    return COMPLETE if complete else STOPPED


if __name__ == "__main__":
    raise SystemExit(main())
