"""Measurement of one setting per process, shared by the budget tools: the v1.0 text budget
(`tools/text_budget.py`) and the v1.1 Stage 1 measurements (`tools/v11_budget/`).

A setting runs in its own process (`run_measurement`), so that the driver memory belongs to it
only; an out-of-memory end of the process (`is_out_of_memory`: an out-of-memory message of PyTorch
or of its CPU allocator, a kill by the system, or a Metal abort on a memory shortage) or a timeout
is recorded as a result in oom.jsonl and raised as `DoesNotFit`, and any other failure stops the
tool. No child outlives the tool: the tool turns SIGTERM and SIGHUP into SystemExit
(`exit_on_signals`), so that its `finally` kills the child's process group, and a child started
through `tools.measured_child` ends at once when its parent is gone, whatever signal ended the
parent, SIGKILL included. A measured child reads its standard input from /dev/null, never from the
tool's: a terminal that went away leaves the tool's standard input invalid, and a Python started
on it dies before its first line ("init_sys_streams: can't initialize sys standard streams";
owner, 2026-11-30). Each record is written whole (`append_lines`), so a kill leaves no torn line.
These are the v1.0 functions of `tools/text_budget.py`, moved, with the name of a setting and the
file of its records as parameters whose defaults are those of v1.0.

`steady_state` serves the v1.1 timings only (owner, 2026-12-02; docs/method.md section 26.10): it
runs a setting's own workload until its time per iteration is steady (Georges, Buytaert &
Eeckhout 2007, section 4.2), the one implementation that M1 (`tools/v11_budget/step.py`) and M6
and M7 (`tools/v11_budget/latency.py`) share.
"""

import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from equipoise.runtime.files import write_atomically
from tools.measured_child import PARENT_VARIABLE

Record = dict[str, Any]
"""One measurement record."""

TIMEOUT = 1800
"""Time limit of one measurement process, in seconds (method.md section 18.7)."""
OUT_OF_MEMORY, OVER_TIME = "out of memory", "timeout"
METAL_OUT_OF_MEMORY = ("Insufficient Memory", "kIOGPUCommandBufferCallbackErrorOutOfMemory")
"""Texts of a Metal driver abort on a memory shortage."""
CUDA_OUT_OF_MEMORY = (
    "torch.OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_ALLOC_FAILED",
)  # fmt: skip
"""Texts of an allocation failure on CUDA: PyTorch's `torch.OutOfMemoryError` (whose message is
"CUDA out of memory"), and cuBLAS's and cuDNN's own status names when their workspace cannot be
allocated (owner, 2026-12-03)."""
CPU_OUT_OF_MEMORY = "can't allocate memory"
"""The text of PyTorch's CPU allocator when an allocation fails ("DefaultCPUAllocator: can't
allocate memory")."""


def child_environment() -> dict[str, str]:
    """The environment of a measured child: this process's, without bytecode files, with this
    process's PID as the child's parent (`tools.measured_child.exit_with_parent`)."""
    return dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **{PARENT_VARIABLE: str(os.getpid())})


def exit_on_signals() -> None:
    """In a tool that runs measured children: SIGTERM and SIGHUP (what closing the Terminal
    window sends) raise SystemExit, so that the `finally` of `run_measurement` runs and kills the
    child's process group, as on Ctrl-C. A signal the tool was started ignoring stays ignored:
    under `nohup` SIGHUP is ignored, so that closing the terminal leaves the unit running."""

    def stop(signum: int, frame) -> None:
        raise SystemExit(128 + signum)

    for name in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(name) is not signal.SIG_IGN:
            signal.signal(name, stop)


def read_lines(path: Path) -> list[Record]:
    """The records of a JSON-lines file, none if it does not exist. ValueError naming the file
    and the line for a line that is not one JSON record (a line torn by a kill)."""
    if not path.exists():
        return []
    records = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            raise ValueError(
                f"{path}:{number}: a torn or unreadable line; move the file aside or remove the "
                "line, then run the same command"
            ) from None
    return records


def append_lines(path: Path, records: list[Record]) -> None:
    """Rewrite `path` atomically with `records` added (one write, flushed and synced, then
    renamed): a kill leaves the file as it was or with every record, never a torn line."""
    lines = [*read_lines(path), *records]
    text = "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines)
    write_atomically(path, lambda file: file.write(text.encode()))


def key(dim: int, depth: int, seq: int, batch: int, model: str, layout: str) -> str:
    return f"{dim}x{depth} S{seq} B{batch} {model} {layout}"


STARTED = time.perf_counter()
"""The start of the tool; log lines record the seconds elapsed since then."""


def elapsed() -> str:
    return f"{time.perf_counter() - STARTED:.1f} s"


def log(out: Path, message: str) -> None:
    line = f"{elapsed()} {message}"
    print(line, flush=True)
    with open(out / "timing.log", "a") as handle:
        handle.write(line + "\n")


def is_out_of_memory(returncode: int, stderr: str) -> bool:
    """Out of memory: an out-of-memory error message (PyTorch's "out of memory", the CPU
    allocator's "can't allocate memory", or a text of CUDA_OUT_OF_MEMORY), a kill by the system
    (exit 137, signal 9), or SIGABRT (exit 134, signal 6) with a text of METAL_OUT_OF_MEMORY in
    the error output."""
    message = stderr.lower()
    if returncode in (137, -9) or "out of memory" in message or CPU_OUT_OF_MEMORY in message:
        return True
    if any(text in stderr for text in CUDA_OUT_OF_MEMORY):
        return True
    return returncode in (134, -6) and any(text in stderr for text in METAL_OUT_OF_MEMORY)


def out_of_memory_message(stderr: str) -> str | None:
    """The last line of `stderr` that says the process ran out of memory (the texts of
    `is_out_of_memory`), stripped; None if no line does (a kill by the system)."""
    texts = ("out of memory", CPU_OUT_OF_MEMORY, *CUDA_OUT_OF_MEMORY, *METAL_OUT_OF_MEMORY)
    found = [line.strip() for line in stderr.splitlines()
             if any(t.lower() in line.lower() for t in texts)]  # fmt: skip
    return found[-1] if found else None


class DoesNotFit(Exception):
    """A measurement process ran out of memory or over the time limit; `reason` is OUT_OF_MEMORY
    or OVER_TIME."""

    def __init__(self, name: str, reason: str) -> None:
        super().__init__(f"{name}: {reason}")
        self.reason = reason


def run_child(
    out: Path,
    command: list[str],
    env: Mapping[str, str],
    fields: Mapping[str, Any],
    timeout: float,
    name: str,
    messages: list | None = None,
) -> tuple[str, str | None, int]:
    """Run the command followed by one --<field>=<value> per field of `fields` in its own process
    and return its standard output, the reason it did not fit (None, OUT_OF_MEMORY or OVER_TIME)
    and its exit code; with `messages`, the out-of-memory line of an out of memory is appended
    to it (`out_of_memory_message`). Its standard error is appended to measure-stderr.log in
    `out` under `name`. Exits with 1 on a failure that is not an out of memory. The process
    reads /dev/null as its standard input and runs in a new session, and on timeout, on a
    KeyboardInterrupt or on any other exit of this process its whole process group is killed."""
    arguments = [f"--{field}={value}" for field, value in fields.items()]
    process = subprocess.Popen(
        command + arguments,
        stdin=subprocess.DEVNULL,  # never the tool's, which a closed terminal leaves invalid
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        reason = None if process.returncode == 0 else OUT_OF_MEMORY
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        reason = OVER_TIME
    finally:
        # On a KeyboardInterrupt or any other exit of this process, no child is left running.
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    with open(out / "measure-stderr.log", "a") as handle:
        handle.write(f"--- {elapsed()} {name} exit {process.returncode}\n")
        handle.write(stderr)
    if reason == OUT_OF_MEMORY and not is_out_of_memory(process.returncode, stderr):
        log(out, f"FAILED {name} exit {process.returncode}")
        sys.exit(1)
    if reason == OUT_OF_MEMORY and messages is not None:
        messages.append(out_of_memory_message(stderr))
    return stdout, reason, process.returncode


def run_measurement(
    out: Path,
    command: list[str],
    env: Mapping[str, str],
    fields: Mapping[str, Any],
    timeout: float = TIMEOUT,
    name: str | None = None,
    records: str = "measurements.jsonl",
    with_message: bool = False,
) -> Record:
    """Measure one setting in its own process (`run_child`: the command followed by one
    --<field>=<value> per field of `fields`; for v1.0 --dim, --depth, --seq, --batch, --model and
    --layout) and return its record, appended to `records` (measurements.jsonl for v1.0) in
    `out`. The setting is named `name` in the logs and in oom.jsonl, by default `key(**fields)`.

    Raises DoesNotFit if the process ran out of memory (`is_out_of_memory`) or over `timeout`
    seconds, after appending the key and the reason to oom.jsonl, and `with_message` the
    out-of-memory line (`message`, null for a timeout or a kill); exits with 1 on any other
    failure (method.md section 18.7 explains why such a setting cannot fit)."""
    name = key(**fields) if name is None else name
    log(out, f"start {name}")
    messages: list = []
    stdout, reason, returncode = run_child(out, command, env, fields, timeout, name, messages)
    if reason is not None:
        failure = {"key": name, "exit": returncode, "reason": reason}
        if with_message:
            failure["message"] = messages[0] if messages else None
        append_lines(out / "oom.jsonl", [failure])
        shown = "OOM" if reason == OUT_OF_MEMORY else f"TIMEOUT after {timeout} s"
        log(out, f"{shown} {name} (exit {returncode})")
        raise DoesNotFit(name, reason)
    record = json.loads(stdout.strip().splitlines()[-1])
    append_lines(out / records, [record])
    log(out, f"done {name}")
    return record


STEADY_WINDOW, STEADY_THRESHOLD, STEADY_LIMIT = 10, 0.02, 30
"""The steady state of a setting (Georges, Buytaert & Eeckhout 2007, "Statistically rigorous
Java performance evaluation", OOPSLA, section 4.2): its own workload is run until the coefficient
of variation of the last STEADY_WINDOW iterations' times falls below STEADY_THRESHOLD, for at most
STEADY_LIMIT iterations. k = 10 and CoV < 0.02 are their evaluation's values (section 6.2.2:
"following Section 4.2, we retain k = 10 iterations per VM invocation for which the CoV is
smaller than 0.02"); section 4.2 caps the iterations at a q it gives no value, so the cap of 30
is this project's choice, after the 30 iterations per invocation of their section 6.1 (owner,
2026-12-02)."""


def coefficient_of_variation(values: list[float]) -> float:
    """The sample standard deviation of `values` over their mean."""
    return statistics.stdev(values) / statistics.fmean(values)


def steady_state(
    iteration: Callable[[], float],
    window: int = STEADY_WINDOW,
    threshold: float = STEADY_THRESHOLD,
    limit: int = STEADY_LIMIT,
) -> Record:
    """Run `iteration`, which runs one iteration of a setting's workload and returns its seconds,
    until the coefficient of variation of the last `window` seconds is below `threshold`, for at
    most `limit` iterations. When the limit comes first the measurement goes on all the same and
    the record says that the steady state was not reached (Barrett et al. 2017, "Virtual machine
    warmup blows hot and cold": a steady state is checked, never assumed, and reported when not
    reached). The record: the rule, the iterations run, every iteration's seconds, the final
    coefficient of variation and whether it was below the threshold."""
    if not 2 <= window <= limit or not threshold > 0:
        raise ValueError(f"2 ≤ window ≤ limit and threshold > 0: {window}, {limit}, {threshold}")
    seconds: list[float] = []
    cov = math.inf
    while len(seconds) < limit:
        seconds.append(iteration())
        if len(seconds) >= window:
            cov = coefficient_of_variation(seconds[-window:])
            if cov < threshold:
                break
    return {"window": window, "threshold": threshold, "limit": limit,
            "iterations": len(seconds), "seconds": seconds, "cov": cov,
            "steady": cov < threshold}  # fmt: skip


def add_steady_arguments(parser: Any) -> None:
    """--steady-window, --steady-threshold and --steady-limit (`steady_state`)."""
    parser.add_argument(
        "--steady-window",
        type=int,
        default=STEADY_WINDOW,
        help="k: the last iterations whose coefficient of variation is read",
    )
    parser.add_argument(
        "--steady-threshold",
        type=float,
        default=STEADY_THRESHOLD,
        help="the coefficient of variation below which the setting is steady",
    )
    parser.add_argument("--steady-limit", type=int, default=STEADY_LIMIT,
                        help="the most iterations run before measuring all the same")  # fmt: skip
