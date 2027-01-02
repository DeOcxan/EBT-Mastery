"""M1: step time, peak memory and FLOPs per step of both families on random tokens, one process
per setting (Stage 1, M1; owner, 2026-11-28).

The grid: at context 256 (item 3), the sizes 128 × 4, 256 × 6, 384 × 6 and 512 × 8, the
micro-batches 8, 16, 32 and 64, and the autoregressive model with the EBT at k = 2, 3 and 4: 64
settings; and the context-128 comparison at 256 × 6 only, which links to the v1.0 measurements
made at S = 128: 16 more, 80 in all, about 2.7 to 5.3 h at 2 to 4 minutes each.

Each setting runs `tools.v11_budget.step` in its own process (`tools.measurement.run_measurement`,
started through `tools.measured_child`), its record appended to hardware.jsonl; an out of memory or
a timeout is recorded in oom.jsonl as a result and the measurement goes on; any other failure stops
the tool. v1.1 is timed on CUDA only (--device cuda, the default; owner, 2026-12-31; method.md
section 26.12): each process is configured by `equipoise.runtime.device.select_device`
(deterministic algorithms, strict float32, CUBLAS_WORKSPACE_CONFIG set in its environment before it
starts), and memory.json holds the GPU's memory (`equipoise.runtime.memory.free_memory`) and the
time limit (`tools.v11_budget.machine`); --device cpu runs the same path for the tests. A directory
of one platform is never resumed on another. A rerun skips every setting in
hardware.jsonl or oom.jsonl; --max-hours is honoured between settings. Before the first setting it
measures, an invocation waits for a settled machine, the 1-minute load average at or below
--settle-load (1.5) for at most --settle-minutes (15), and records the wait in command.json
(`common.settle`); then, first, the heat soak (`tools.v11_budget.heat_soak`, owner, 2026-12-02):
the largest setting of the grid that fits in memory, trained for at least 10 one-minute windows and
then until the medians of two consecutive windows differ by less than 1%, for at most 30, recorded
in command.json (`heat_soak`), so that both runs of M1 are measured from the same thermal state.
The settings of each size then run in an order drawn from --order-seed
(`common.measurement_order`; owner, 2027-01-01): the autoregressive model and the EBT at each k
interleaved, so that the drift of a machine over the hours falls on both families alike; the
seed is recorded in the invocation and each record holds its position. Each setting reaches its
own steady state before its timed steps (`step.py`), and records the thermal state at its start
and end: NVML's temperature, SM clock and clocks event reasons.
SIGTERM and SIGHUP end the tool as Ctrl-C does, the child's process group killed, and a child whose
parent is gone ends itself (`tools.measured_child`)."""

import argparse
import contextlib

from equipoise.config import HEAD_WIDTH, Family
from equipoise.experiments.cli import V1_1_DEVICES
from equipoise.experiments.units import Deadline
from equipoise.results import read_json, write_json
from tools import measured_child
from tools.measurement import (
    TIMEOUT,
    DoesNotFit,
    add_steady_arguments,
    exit_on_signals,
    run_measurement,
)
from tools.v11_budget import heat_soak, machine
from tools.v11_budget.common import (
    add_dry_run_argument,
    add_order_argument,
    add_settle_arguments,
    check_order,
    measurement_order,
    read_lines,
    record_in_invocation,
    record_order,
    run_settings,
    settle_before_first,
    sizes,
)
from tools.v11_budget.step import key

SIZES = ("128x4", "256x6", "384x6", "512x8")
CONTEXT = 256
COMPARISON_CONTEXT, COMPARISON_SIZE = 128, "256x6"
MICRO_BATCHES = (8, 16, 32, 64)
STEPS = (2, 3, 4)
RECORDS = "hardware.jsonl"
CHILD = "tools.v11_budget.step"
"""The module each setting's process runs."""


def grid(args: argparse.Namespace) -> list[dict]:
    """The fields of every setting, in the order measured. The evaluation at the evaluated
    inference (the EBT at 4 steps) does not depend on the training k, so it is timed once per
    family, size and micro-batch: by the autoregressive setting, and by the EBT's at the largest
    k (k = 4 by default)."""
    evaluated = max(args.steps)
    models = [(str(Family.AUTOREGRESSIVE), 0), *((str(Family.EBT), k) for k in args.steps)]
    points = [(size, args.context) for size in sizes(args.sizes)]
    points += [(size, args.comparison_context) for size in sizes(args.comparison_sizes)]
    return [
        {"dim": dim, "depth": depth, "seq": seq, "batch": batch, "model": model, "steps": steps,
         "evaluate": int(steps in (0, evaluated))}
        for (dim, depth), seq in points
        for batch in args.micro_batches
        for model, steps in models
    ]  # fmt: skip


def name(fields: dict) -> str:
    return key(fields["dim"], fields["depth"], fields["seq"], fields["batch"], fields["model"],
               fields["steps"] or None)  # fmt: skip


def dry_grid(args: argparse.Namespace) -> None:
    """The grid of a dry run (--dry-run): the first size and micro-batch, the autoregressive
    model and the EBT at the first k, no comparison context: 2 settings, about a minute, after
    one window of the heat soak (`heat_soak.soak`)."""
    args.sizes, args.micro_batches = args.sizes[:1], args.micro_batches[:1]
    args.steps, args.comparison_sizes = args.steps[:1], []


def size_of(fields: dict) -> tuple[int, int, int]:
    """The group of a setting in the measured order: its size at its context."""
    return fields["dim"], fields["depth"], fields["seq"]


def check(args: argparse.Namespace) -> None:
    """Before the invocation is recorded: the order of a resumed run (`common.check_order`)."""
    check_order(args)


def run(args: argparse.Namespace) -> bool:
    out = args.output
    if args.dry_run:
        dry_grid(args)
    exit_on_signals()
    env = machine.child_environment(args.device)
    if (out / "memory.json").exists():
        machine.check_resume(read_json(out / "memory.json"), args.device)
    else:
        write_json(out / "memory.json", machine.memory_record(args.device, args.timeout))
    done = {r["key"] for r in read_lines(out / RECORDS)} | {
        r["key"] for r in read_lines(out / "oom.jsonl")
    }
    command = measured_child.command(CHILD)
    extra = {"device": args.device, "evaluation-warmup": args.evaluation_warmup,
             "repeats": args.repeats, "vocabulary": args.vocabulary,
             "head-width": args.head_width, "steady-window": args.steady_window,
             "steady-threshold": args.steady_threshold,
             "steady-limit": args.steady_limit}  # fmt: skip
    settings = grid(args)
    record_order(args)
    settle = settle_before_first(args)

    def before_first() -> None:
        """The settled machine, then the heat soak, before the first setting measured."""
        settle()
        record_in_invocation(out, args.command, "heat_soak", heat_soak.soak(args, env, settings))

    def setting(position: int, fields: dict):
        order = {"order-seed": args.order_seed, "order-position": position}

        def measure() -> None:
            # An out of memory or a timeout is a result, recorded in oom.jsonl.
            with contextlib.suppress(DoesNotFit):
                run_measurement(
                    out,
                    command,
                    env,
                    {**fields, **extra, **order},
                    args.timeout,
                    name=name(fields),
                    records=RECORDS,
                    with_message=True,
                )

        return name(fields), measure

    return run_settings(
        (setting(p, f) for p, f in measurement_order(settings, size_of, args.order_seed)),
        done,
        Deadline(args.max_hours),
        before_first=before_first,
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sizes", nargs="+", default=list(SIZES), help="DIMxDEPTH")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--comparison-context", type=int, default=COMPARISON_CONTEXT)
    parser.add_argument("--comparison-sizes", nargs="*", default=[COMPARISON_SIZE])
    parser.add_argument("--micro-batches", type=int, nargs="+", default=list(MICRO_BATCHES))
    parser.add_argument("--steps", type=int, nargs="+", default=list(STEPS))
    parser.add_argument("--device", default="cuda", choices=list(V1_1_DEVICES))
    parser.add_argument("--evaluation-warmup", type=int, default=2,
                        help="untimed evaluation calls before the timed ones")  # fmt: skip
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--vocabulary", type=int, default=27)
    parser.add_argument("--head-width", type=int, default=HEAD_WIDTH)
    parser.add_argument("--timeout", type=float, default=TIMEOUT, help="seconds per setting")
    add_steady_arguments(parser)
    add_settle_arguments(parser)
    add_order_argument(parser)
    heat_soak.add_arguments(parser)
    add_dry_run_argument(parser)
