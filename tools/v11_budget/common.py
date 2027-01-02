"""What every Stage 1 subcommand shares: the record of its invocations, its records written
setting by setting, the deadline of --max-hours and the conditions of a measurement; and, for the
timing subcommands only (measure, latency, energy-check), the wait for a settled machine before
the first setting of an invocation (`settle`; owner, 2026-11-30; on CUDA the GPU's own idleness,
`settle_gpu`, owner, 2026-12-03), recorded in the invocation as M1's heat soak is
(`record_in_invocation`; owner, 2026-12-02)."""

import argparse
import dataclasses
import os
import random
import time
from collections.abc import Callable, Hashable, Iterable, Sequence
from pathlib import Path

import torch

from equipoise.experiments.units import Deadline
from equipoise.metrics.latency import conditions
from equipoise.results import read_json, write_json
from equipoise.runtime import nvml
from equipoise.runtime.device import platform_differences
from equipoise.version import __version__
from tools.measurement import append_lines, read_lines
from tools.tool_fingerprint import tool_fingerprint
from tools.v11_budget import machine

__all__ = [
    "add_settle_arguments",
    "append_lines",
    "begin",
    "conditions_of",
    "read_lines",
    "record_in_invocation",
    "record_settle",
    "run_settings",
    "settle",
    "sizes",
]

COMMANDS = "command.json"
RESULTS = Path(__file__).resolve().parents[2] / "results"
"""The repository's results: a dry run never writes there."""
SETTLE_LOAD, SETTLE_MINUTES, SETTLE_POLL_SECONDS = 1.5, 15.0, 30.0
"""The settled machine a timing subcommand waits for before its first setting: the 1-minute load
average at or below SETTLE_LOAD, read every SETTLE_POLL_SECONDS, for at most SETTLE_MINUTES
(owner, 2026-11-30). SETTLE_LOAD is 1.5 (owner, 2026-12-01): above this machine's idle load
after a reboot, 0.5 to 1.3, and below the loads at which two M1 runs disagreed, about 2.5
(docs/reproducing.md, "The timing units")."""


UNMIXED_EXEMPT = {"discard"}
"""Subcommands that write no record, only marks in command.json: a later discard by newer code is
accepted (`check_unmixed`)."""


def check_unmixed(recorded: dict, subcommand: str, fingerprint: str, platform: dict) -> None:
    """Before an invocation is recorded and before any work (owner, 2026-12-03: no record is
    reused or resumed on any mismatch): ValueError unless every live (not discarded) invocation
    of `subcommand` in the directory's command.json (`recorded`) has the code fingerprint
    `fingerprint` and, where it records one, the platform `platform` (torch version, device type
    and GPU identity, compared by `runtime.device.platform_differences`: a null GPU field is a
    mismatch). A directory never mixes the records of two codes or two platforms;
    another code or platform starts after a discard, or in a directory of its own."""
    if subcommand in UNMIXED_EXEMPT:
        return
    for invocation in recorded.get(subcommand, []):
        if "discarded" in invocation:
            continue
        if invocation["code_fingerprint"] != fingerprint:
            raise ValueError(
                f"{subcommand} was run in this directory by other code "
                f"({invocation['code_fingerprint']}, now {fingerprint}): discard its records "
                "first, or measure into a directory of its own"
            )
        found = invocation.get("platform")
        if found is not None and platform_differences(found, platform):
            raise ValueError(
                f"{subcommand} was run in this directory on another platform ({found}, now "
                f"{platform}): results are not guaranteed reproducible across platforms; "
                "measure into a directory of its own"
            )


def begin(out: Path, subcommand: str, module: str, argv: list[str], platform: dict) -> None:
    """Record this invocation in out/command.json, after `check_unmixed`: per subcommand, every
    invocation's argv, the code version, the start time, the code fingerprint of the
    subcommand's own module `module` (for example "tools.v11_budget.measure"), which covers
    exactly the code it runs, and the platform it runs on (`machine.invocation_platform`)."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / COMMANDS
    recorded = read_json(path) if path.exists() else {}
    fingerprint = tool_fingerprint(module)
    check_unmixed(recorded, subcommand, fingerprint, platform)
    recorded.setdefault(subcommand, []).append(
        {
            "argv": argv,
            "version": __version__,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "code_fingerprint": fingerprint,
            "platform": platform,
        }
    )
    write_json(path, recorded)


def one_minute_load() -> float:
    """The 1-minute load average of the machine now."""
    return os.getloadavg()[0]


def settle(
    threshold: float,
    minutes: float,
    load: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
    poll: float = SETTLE_POLL_SECONDS,
) -> dict:
    """Wait until the 1-minute load average (`load`, by default `one_minute_load`) is at or
    below `threshold`, reading it every `poll` seconds, for at most `minutes`; when the time runs
    out, return anyway. The record of the wait: the threshold and the limit, the seconds waited,
    the load when the measurement starts and whether it had settled. `sleep` and `clock` default
    to time.sleep and time.monotonic, looked up at the call."""
    load = one_minute_load if load is None else load
    sleep = time.sleep if sleep is None else sleep
    clock = time.monotonic if clock is None else clock
    begun, limit = clock(), minutes * 60
    now = load()
    if now > threshold:
        print(f"waiting for the 1-minute load average to fall to {threshold} (now {now:.2f}), "
              f"at most {minutes:g} min", flush=True)  # fmt: skip
    while now > threshold and clock() - begun < limit:
        sleep(max(min(poll, limit - (clock() - begun)), 0.0))
        now = load()
    record = {
        "load_threshold": threshold,
        "limit_minutes": minutes,
        "waited_seconds": clock() - begun,
        "load_at_start": now,
        "settled": now <= threshold,
    }
    if not record["settled"]:
        print(f"the load average is still {now:.2f} after {minutes:g} min: starting anyway, "
              "recorded as not settled", flush=True)  # fmt: skip
    return record


GPU_IDLE_PERCENT = 5
"""The GPU utilization at or below which a CUDA device counts as idle before a timing (this
project's convention, owner, 2026-12-03)."""


def settle_gpu(
    threshold: float,
    minutes: float,
    read: Callable[[], dict],
    load: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
    poll: float = SETTLE_POLL_SECONDS,
) -> dict:
    """On CUDA, wait until the GPU itself is idle: its utilization (`read`, NVML's
    `runtime.nvml.utilization`) at or below `threshold` percent, read every `poll` seconds, for
    at most `minutes`; then start anyway, recorded as not settled. This is pyperf's idle-machine
    practice adapted to a GPU in a shared host (this project's convention, owner, 2026-12-03): in
    a container the load average is the shared host's, so it is recorded (`load_at_start`), not
    waited on, and so are the compute processes NVML lists (`compute_processes_at_start`, with
    the reason where they could not be read): in a container that list is not reliable (NVML's
    reference says nothing of PID namespaces). A utilization NVML cannot read is not settled,
    with the reason."""
    load = one_minute_load if load is None else load
    sleep = time.sleep if sleep is None else sleep
    clock = time.monotonic if clock is None else clock
    begun, limit = clock(), minutes * 60

    def unreadable(reading: dict) -> str | None:
        return reading["reason"] or reading["unread"].get("gpu_percent")

    def idle(reading: dict) -> bool:
        return unreadable(reading) is None and reading["gpu_percent"] <= threshold

    now = read()
    while not idle(now) and unreadable(now) is None and clock() - begun < limit:
        sleep(max(min(poll, limit - (clock() - begun)), 0.0))
        now = read()
    if not idle(now):
        print(f"the GPU is not idle ({now}) after the wait: starting anyway, recorded as not "
              "settled", flush=True)  # fmt: skip
    return {
        "utilization_threshold": threshold,
        "limit_minutes": minutes,
        "waited_seconds": clock() - begun,
        "utilization_at_start": now["gpu_percent"],
        "compute_processes_at_start": now["compute_processes"],
        "compute_processes_reason": now["reason"] or now["unread"].get("compute_processes"),
        "reason": unreadable(now),
        "load_at_start": load(),
        "settled": idle(now),
    }


def settle_for(device: str, load_threshold: float, minutes: float) -> dict:
    """The wait before a timing: for the GPU on CUDA (`settle_gpu`), for the 1-minute load
    average elsewhere (`settle`)."""
    if machine.device_type(device) == "cuda":
        index = machine.device_index(device)
        return settle_gpu(GPU_IDLE_PERCENT, minutes, lambda: nvml.utilization(index))
    return settle(load_threshold, minutes)


def record_in_invocation(out: Path, subcommand: str, field: str, record: dict) -> None:
    """Add `record` as `field` to this invocation, the last of `subcommand` in
    out/command.json: the wait for a settled machine (`settle`) or M1's heat soak
    (`heat_soak`)."""
    path = out / COMMANDS
    recorded = read_json(path)
    recorded[subcommand][-1][field] = record
    write_json(path, recorded)


def record_settle(out: Path, subcommand: str, record: dict) -> None:
    """Add the record of the wait (`settle`) to this invocation."""
    record_in_invocation(out, subcommand, "settle", record)


def settle_before_first(args: argparse.Namespace) -> Callable[[], None]:
    """For `run_settings`: wait for the settled machine of --settle-load and --settle-minutes and
    record the wait in this invocation of args.command."""

    def wait() -> None:
        record = settle_for(args.device, args.settle_load, args.settle_minutes)
        record_settle(args.output, args.command, record)

    return wait


ORDER_SEED = 0
"""The seed of the order in which the timing subcommands measure their settings
(`measurement_order`; owner, 2027-01-01), recorded in each invocation and each record."""


def measurement_order(
    settings: Sequence, group: Callable[[object], Hashable], seed: int
) -> list[tuple[int, object]]:
    """The settings in the order they are measured, each with its position in it: in groups of
    equal `group` (the model size), the groups in their given order, the settings of each group in
    an order drawn from `seed`, so that the drift of a machine over the hours of a run falls on
    both families alike (setup randomization: "runs each experiment in many different
    experimental setups", Mytkowicz et al. 2009, section 1; owner, 2027-01-01). The order is the
    same for the same settings and seed, so a resumed run, which skips the settings already
    recorded, continues it. It is drawn as sort keys from `random.Random(seed).random()`, whose
    sequence Python keeps for a seed ("The generator's random() method will continue to produce
    the same sequence when the compatible seeder is given the same seed", Python 3.12, `random`,
    "Notes on Reproducibility"), which `shuffle` is not promised to."""
    draw = random.Random(seed)
    ordered = []
    for key in dict.fromkeys(group(setting) for setting in settings):
        members = [setting for setting in settings if group(setting) == key]
        keys = [draw.random() for _ in members]
        ordered += [members[i] for i in sorted(range(len(members)), key=keys.__getitem__)]
    return list(enumerate(ordered))


def order_record(seed: int, position: int) -> dict:
    """What each record of a timing subcommand holds of its order: the seed and its position."""
    return {"seed": seed, "position": position}


def add_order_argument(parser: argparse.ArgumentParser) -> None:
    """--order-seed, of the timing subcommands measure and latency (`measurement_order`)."""
    parser.add_argument("--order-seed", type=int, default=ORDER_SEED,
                        help="the seed of the order of the settings within each size")  # fmt: skip


def check_order(args: argparse.Namespace) -> None:
    """Before the invocation is recorded: ValueError if a live invocation of args.command in the
    directory measured in the order of another seed, since a resumed run must continue the same
    order."""
    path = args.output / COMMANDS
    recorded = read_json(path).get(args.command, []) if path.exists() else []
    seeds = {i["order"]["seed"] for i in recorded if "discarded" not in i and "order" in i}
    if seeds - {args.order_seed}:
        raise ValueError(
            f"{args.output} was measured in the order of seed {sorted(seeds)}, not "
            f"{args.order_seed}: resume with the same --order-seed"
        )


def record_order(args: argparse.Namespace) -> None:
    """Add the seed of the order (`measurement_order`) to this invocation."""
    record_in_invocation(args.output, args.command, "order", {"seed": args.order_seed})


def add_dry_run_argument(parser: argparse.ArgumentParser) -> None:
    """--dry-run, of the timing subcommands: the real launch path on a tiny grid, into a scratch
    directory (the full pipeline integration-tested, ML Test Score, Breck et al. 2017; as
    PyTorch Lightning's `fast_dev_run`)."""
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="a tiny grid, everything else unchanged; refuses an output under results/",
    )


def check_dry_run(args: argparse.Namespace) -> None:
    """ValueError, before anything is recorded, for a dry run whose output lies under the
    repository's results/."""
    if getattr(args, "dry_run", False) and args.output.resolve().is_relative_to(RESULTS.resolve()):
        raise ValueError(
            f"a dry run writes into a scratch directory, never under {RESULTS}: {args.output}"
        )


def add_settle_arguments(parser: argparse.ArgumentParser) -> None:
    """--settle-load and --settle-minutes, of the timing subcommands only (measure, latency)."""
    parser.add_argument(
        "--settle-load",
        type=float,
        default=SETTLE_LOAD,
        help="the 1-minute load average to wait for before the first setting",
    )
    parser.add_argument(
        "--settle-minutes",
        type=float,
        default=SETTLE_MINUTES,
        help="the longest wait for it; then the measurement starts anyway",
    )


def run_settings(
    settings: Iterable[tuple[str, Callable[[], None]]],
    done: set[str],
    deadline: Deadline,
    clock: Callable[[], float] = time.monotonic,
    before_first: Callable[[], None] | None = None,
) -> bool:
    """Run each setting not in `done`, in order; False if the time left fell below the longest
    setting so far (the same command continues), as the evaluation stages run their items.
    `before_first` runs once, before the first setting that is not in `done` (the wait for a
    settled machine of the timing subcommands); its time counts against the deadline."""
    longest = 0.0
    for key, run in settings:
        if key in done:
            continue
        if before_first is not None:
            before_first()
            before_first = None
        remaining = deadline.remaining()
        if remaining is not None and remaining <= longest:
            return False
        start = clock()
        run()
        longest = max(longest, clock() - start)
    return True


def conditions_of(
    device: torch.device, batch: int, length: int, temperature: float | None = None
) -> dict:
    """The conditions of a measurement now (`metrics.latency.conditions`, the device's
    configuration among them)."""
    precision = str(torch.get_default_dtype())
    return dataclasses.asdict(conditions(device, batch, length, precision, temperature))


def sizes(values: list[str]) -> list[tuple[int, int]]:
    """Model sizes given as DIMxDEPTH."""
    parsed = []
    for value in values:
        dim, depth = value.lower().split("x")
        parsed.append((int(dim), int(depth)))
    return parsed
