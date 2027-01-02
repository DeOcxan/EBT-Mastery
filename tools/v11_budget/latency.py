"""M6 and M7: latency repeatability and the generation cost per character, on untrained models
(Stage 1, M6 and M7; design.md section 4.9, items 11, 12 and 16; owner, 2026-11-28).

M6, latency.jsonl: for each size (default 256 × 6 and 384 × 6), family, knob (1 and 8) and batch
size (1, 8, 32), ten timings of the time to first character and of the throughput
(`metrics.latency.time_to_first_character`, `throughput`), each of --repeats timed calls (200)
after the setting's steady state, with the key-value cache of the autoregressive model and the
cached observed stream of the EBT (each family's best exact implementation, item 16), at
temperature 1.
Each timing is a setting, with its `Conditions`. Repeatability is the spread of the ten medians
and of the ten 90th percentiles against the 10% floor of C6 (`project.markdown` shows it).

M7, generation.jsonl: per size, family, knob and sample length (--lengths, default 64 and 256:
the cost per character grows with the position, so one short length would underestimate a long
sample), the time per character of a throughput timing of --generation-repeats calls at each
batch size, and the analytic generation FLOPs per character of the sampler at that length, with
the uncached comparison line (`Generated.generation_flops`, `uncached_generation_flops`), at
temperature 1: the cost does not depend on the temperature, and the temperature grid is item 11,
open. The weights are untrained: neither time nor FLOPs depends on them.

The settings of a size, both families, every knob, batch size and length, and each setting's
timings, run in an order drawn from --order-seed (`common.measurement_order`; owner, 2027-01-01),
recorded in this invocation in command.json and in each record with the setting's position.

Before the timed calls of each timing, as before each batch size's timed calls of M7, the
setting reaches its steady state (`tools.measurement.steady_state`, the one implementation M1
shares; owner, 2026-12-02): calls of the timed kind are run until the coefficient of variation of
the last 10 calls' times is below 0.02, for at most 30 calls, in place of the fixed warm-up calls
of before (10 for M6, 1 for M7); then one untimed call after the timing's peak reset (`WARMUP`),
then the timed calls, steady or not. The record holds the calls
run, the final coefficient of variation and whether the steady state was reached
(`steady_state`). The thermal state (`tools.v11_budget.machine.thermal`: NVML's temperature, SM
clock and clocks event reasons) is read before each
steady state and after the timed calls, and recorded in the conditions of each timing with the
device's configuration (`device_settings`). There is no heat soak here: generation did not heat
the Mac of 2 December 2026 (docs/method.md section 26.10), which is not verified on the RTX 4090;
the SM clock at each timing's start and end, which the report shows (`repeatability`), is what
judges it there.

The measurement runs in a child process (`tools.v11_budget.latency`, started through
`tools.measured_child`) with the environment of M1's children (`tools.v11_budget.machine.
child_environment`: on CUDA CUBLAS_WORKSPACE_CONFIG, the child configured by
`equipoise.runtime.device.select_device` before any work), so that it is set before Python starts,
with /dev/null as its standard input. v1.1 is timed on CUDA only (--device cuda, the default;
owner, 2026-12-31); --device cpu runs the same path for the tests. Before the first setting it
measures, the child waits for a settled machine (--settle-load, --settle-minutes, as M1) and records
the wait in this invocation in command.json. The child ends itself when this process is gone, and
SIGTERM and SIGHUP end this process as Ctrl-C does, the child killed (`tools.measurement`). The
child exits 0 when every setting is done and 3 when --max-hours stopped it."""

import argparse
import dataclasses
import json
import math
import os
import signal
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import torch

from equipoise.config import HEAD_WIDTH, Family, TextTransformerConfig
from equipoise.experiments.cli import V1_1_DEVICES
from equipoise.experiments.protocol_config import S2_THINKING
from equipoise.experiments.units import Deadline
from equipoise.metrics.latency import Measure, synchronize, time_generation
from equipoise.results import read_json
from equipoise.runtime.device import select_device
from equipoise.runtime.seeding import make_generator, seed_everything
from equipoise.tasks.families import ADAPTERS
from equipoise.tasks.sampling_adapters import SAMPLING
from tools import measured_child
from tools.measurement import add_steady_arguments, exit_on_signals, steady_state
from tools.v11_budget import machine
from tools.v11_budget.common import (
    add_dry_run_argument,
    add_order_argument,
    add_settle_arguments,
    append_lines,
    check_order,
    measurement_order,
    order_record,
    read_lines,
    record_order,
    run_settings,
    settle_before_first,
    sizes,
)
from tools.v11_budget.step import CANDIDATE

LATENCY, GENERATION = "latency.jsonl", "generation.jsonl"
SIZES = ("256x6", "384x6")
KNOBS = (1, 8)
BATCHES = (1, 8, 32)
TIMINGS, REPEATS = 10, 200
LENGTHS = (64, 256)
GENERATION_REPEATS = 10
COMPLETE, STOPPED = 0, 3
TEMPERATURE = 1.0
CONTEXT = 256


def build(args, size: tuple[int, int], family: Family, device: torch.device):
    dim, depth = size
    model = TextTransformerConfig(args.vocabulary, dim, depth, head_width=args.head_width)
    adapter = ADAPTERS[family]
    seed_everything(0)
    built = adapter.build(adapter.family_config(model, S2_THINKING, 1, CANDIDATE), 0, device)
    return SAMPLING[family].sampler(built, CONTEXT)


PRICING = "--pricing"
"""The flag of a pricing run: one timing per setting, for M1b's pricing of C2, C3 and C6 on a
pod (owner, 2026-12-03); never mixed with M6's repeatability timings in one directory."""


WARMUP = 1
"""The untimed calls of each timing between its peak reset and its timed calls. Every timing
begins with `runtime.memory.start_peak` (`metrics.latency.timed_calls`), whose
`torch.cuda.empty_cache` releases what the caching allocator held after the steady state: "Calling
`empty_cache()` releases all unused cached memory from PyTorch so that those can be used by other
GPU applications" (PyTorch 2.15, "CUDA semantics", "Memory management"). One call of the same
workload after it fills the cache again, so that no timed call allocates afresh
(`Latency.peak_memory_reset`)."""


def timed(own, kind, prompt, batch, characters, knob, seed, repeats, device, args):
    """One timing of `kind` after its steady state: the `Latency` record, with the thermal state at
    its start and end in its conditions, and the steady-state record. The steady state runs first
    (`tools.measurement.steady_state`), then `WARMUP` calls after the peak reset, then the timed
    calls."""

    def call() -> None:
        own.generate(prompt, batch, characters, TEMPERATURE, knob, make_generator(seed))

    def seconds() -> float:
        synchronize(device)
        start = time.perf_counter()
        call()
        synchronize(device)
        return time.perf_counter() - start

    begun = machine.thermal(device)
    steady = steady_state(seconds, args.steady_window, args.steady_threshold, args.steady_limit)
    result = dataclasses.asdict(time_generation(
        kind, own, prompt, batch, characters, knob, temperature=TEMPERATURE, warmup=WARMUP,
        repeats=repeats, seed=seed, device=device, precision=str(torch.get_default_dtype()),
    ))  # fmt: skip
    result["conditions"][machine.THERMAL_KEY] = {
        "start": begun, "end": machine.thermal(device),
    }  # fmt: skip
    return result, steady


def is_pricing(invocation: dict) -> bool:
    """Whether a recorded `latency` invocation (command.json) was a pricing run."""
    return PRICING in invocation["argv"]


def check(args: argparse.Namespace) -> None:
    """Before the invocation is recorded: ValueError if the directory's live `latency`
    invocations measured in the order of another seed (`common.check_order`) or are of the other
    kind (a pricing run beside M6's repeatability timings, or the
    reverse): their records would be read as one."""
    path = args.output / "command.json"
    recorded = read_json(path).get("latency", []) if path.exists() else []
    live = [i for i in recorded if "discarded" not in i]
    check_order(args)
    if any(is_pricing(i) != args.pricing for i in live):
        kind = "a pricing run" if args.pricing else "M6's repeatability timings"
        raise ValueError(
            f"{args.output} holds latency records of the other kind; {kind} goes into a "
            "directory of its own"
        )


def run(args: argparse.Namespace) -> bool:
    """M6 and M7 in a child process (`machine.child_environment`); True when
    every setting is done, False when --max-hours stopped it. A pricing run (`PRICING`) times
    each setting once."""
    if args.pricing:
        args.timings = 1
    exit_on_signals()
    env = machine.child_environment(args.device)
    given = {k: v for k, v in vars(args).items() if k != "output"}
    process = subprocess.Popen(
        [*measured_child.command(__name__), str(args.output), json.dumps(given)],
        stdin=subprocess.DEVNULL,  # never this process's, which a closed terminal leaves invalid
        env=env,
        start_new_session=True,
    )
    try:
        code = process.wait()
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    if code not in (COMPLETE, STOPPED):
        raise RuntimeError(f"the latency measurement process failed with exit {code}")
    return code == COMPLETE


def measure(args: argparse.Namespace) -> bool:
    """Every M6 and M7 setting not yet recorded, in this process, in the order of
    `common.measurement_order` within each size: the families, knobs, batch sizes and each
    setting's timings interleaved."""
    out, device = args.output, select_device(args.device)  # configured on CUDA before any work
    prompt = torch.zeros(args.prompt_length, dtype=torch.long)
    done = {r["key"] for r in read_lines(out / LATENCY)} | {
        r["key"] for r in read_lines(out / GENERATION)
    }
    samplers = {}

    def sampler(size, family):
        """The samplers of one size, both families kept while its settings run, which interleave
        the families (`common.measurement_order`)."""
        if (size, family) not in samplers:
            if any(built != size for built, _ in samplers):
                samplers.clear()
            samplers[size, family] = build(args, size, family, device)
        return samplers[size, family]

    def timing(size, family, knob, batch, index):
        name = f"{size[0]}x{size[1]} {family} knob {knob} batch {batch} timing {index}"

        def measure(order: dict) -> None:
            own = sampler(size, family)
            first, first_steady = timed(own, Measure.TIME_TO_FIRST_CHARACTER, prompt, batch, 1,
                                        knob, index, args.repeats, device, args)  # fmt: skip
            rate, rate_steady = timed(own, Measure.THROUGHPUT, prompt, batch, args.characters,
                                      knob, index, args.repeats, device, args)  # fmt: skip
            append_lines(out / LATENCY, [{
                "key": name, "dim": size[0], "depth": size[1], "family": str(family),
                "knob": knob, "batch": batch, "timing": index,
                "time_to_first_character": first, "throughput": rate,
                "steady_state": {"time_to_first_character": first_steady,
                                 "throughput": rate_steady},
                "order": order,
            }])  # fmt: skip

        return size, name, measure

    def generation(size, family, knob, length):
        name = f"{size[0]}x{size[1]} {family} knob {knob} length {length} generation"

        def measure(order: dict) -> None:
            own = sampler(size, family)
            generated = own.generate(prompt, 1, length, TEMPERATURE, knob, make_generator(0))
            per_batch, conditions, steady = {}, {}, {}
            for batch in args.batches:
                result, steady[str(batch)] = timed(own, Measure.THROUGHPUT, prompt, batch,
                                                   length, knob, 0, args.generation_repeats,
                                                   device, args)  # fmt: skip
                per_batch[str(batch)] = result["median_seconds"] / (batch * length)
                conditions[str(batch)] = result["conditions"]
            append_lines(out / GENERATION, [{
                "key": name, "dim": size[0], "depth": size[1], "family": str(family),
                "knob": knob, "temperature": TEMPERATURE, "characters": length,
                "seconds_per_character": per_batch,
                "generation_flops_per_character": generated.generation_flops / length,
                "uncached_flops_per_character": generated.uncached_generation_flops / length,
                "conditions": conditions, "steady_state": steady, "order": order,
            }])  # fmt: skip

        return size, name, measure

    settings = []
    for size in sizes(args.sizes):
        for family in Family:
            for knob in args.knobs:
                settings += [
                    timing(size, family, knob, batch, index)
                    for batch in args.batches
                    for index in range(args.timings)
                ]
                settings += [generation(size, family, knob, n) for n in args.lengths]
    if args.dry_run:
        settings = settings[:1]  # a dry run: the first timing setting only
    record_order(args)
    ordered = measurement_order(settings, lambda setting: setting[0], args.order_seed)
    return run_settings(
        ((name, partial(run, order_record(args.order_seed, position)))
         for position, (_, name, run) in ordered),
        done,
        Deadline(args.max_hours),
        before_first=settle_before_first(args),
    )  # fmt: skip


def spread(values: list[float]) -> float | None:
    """The relative spread of positive values: max / min − 1."""
    return None if not values else max(values) / min(values) - 1


MEASURES = ("time_to_first_character", "throughput")


def repeatability(records: list[dict]) -> list[dict]:
    """Per size, family, knob and batch: the relative spread of the ten medians and of the ten
    90th percentiles of each measure, against the 10% floor of C6; and the SM clock at the start
    and end of the timing whose clock fell most, marked "↓" beyond `machine.CLOCK_DROP`
    (`machine.clock_label`), "—" where no clock was read."""
    groups = sorted({(r["dim"], r["depth"], r["family"], r["knob"], r["batch"]) for r in records})
    rows = []
    for group in groups:
        at = [r for r in records if (r["dim"], r["depth"], r["family"], r["knob"], r["batch"])
              == group]  # fmt: skip
        row = dict(zip(("dim", "depth", "family", "knob", "batch"), group, strict=True))
        row["timings"] = len(at)
        for measure in MEASURES:
            for statistic in ("median_seconds", "p90_seconds"):
                values = [r[measure][statistic] for r in at]
                row[f"{measure} {statistic} spread"] = spread(values)
        row["within_floor"] = all(
            value is not None and math.log1p(value) <= math.log(1.1)
            for key, value in row.items()
            if key.endswith("spread")
        )
        readings = [r[m]["conditions"].get(machine.THERMAL_KEY) for r in at for m in MEASURES]
        drops = [(d, i) for i, reading in enumerate(readings)
                 if (d := machine.clock_drop(reading)) is not None]  # fmt: skip
        row["sm clock (largest fall)"] = machine.clock_label(readings[max(drops)[1]]) \
            if drops else "—"  # fmt: skip
        rows.append(row)
    return rows


def different_gpus(records: list[dict]) -> str | None:
    """The CRITICAL line when M6's timings ran on more than one GPU (`machine.different_gpus`)."""
    uuids = {u for r in records for m in MEASURES
             if (u := machine.gpu_uuid(r[m]["conditions"]))}  # fmt: skip
    return machine.different_gpus({"M6": uuids})


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sizes", nargs="+", default=list(SIZES), help="DIMxDEPTH")
    parser.add_argument("--knobs", type=int, nargs="+", default=list(KNOBS))
    parser.add_argument("--batches", type=int, nargs="+", default=list(BATCHES))
    parser.add_argument("--timings", type=int, default=TIMINGS)
    parser.add_argument(
        "--pricing",
        action="store_true",
        help="one timing per setting, for M1b's pricing of the evaluation; a directory of its own",
    )
    parser.add_argument("--repeats", type=int, default=REPEATS, help="timed calls per timing")
    parser.add_argument("--characters", type=int, default=64, help="M6's characters per row")
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=list(LENGTHS),
        help="M7's sample lengths: the time per character at each",
    )
    parser.add_argument("--generation-repeats", type=int, default=GENERATION_REPEATS,
                        help="M7's timed calls per length and batch")  # fmt: skip
    parser.add_argument("--prompt-length", type=int, default=1)
    parser.add_argument("--device", default="cuda", choices=list(V1_1_DEVICES))
    parser.add_argument("--vocabulary", type=int, default=27)
    parser.add_argument("--head-width", type=int, default=HEAD_WIDTH)
    add_steady_arguments(parser)
    add_settle_arguments(parser)
    add_order_argument(parser)
    add_dry_run_argument(parser)


if __name__ == "__main__":
    given = argparse.Namespace(output=Path(sys.argv[1]), **json.loads(sys.argv[2]))
    sys.exit(COMPLETE if measure(given) else STOPPED)
