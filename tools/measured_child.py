"""The start of a measured child process, which never outlives the tool that started it.

usage: python -m tools.measured_child MODULE [arguments of MODULE]

The tools that measure in child processes (`tools.measurement.run_child` for M1 and its heat soak,
`tools.v11_budget.latency` for M6 and M7) start each child through this module. It ties the child
to its parent first (`exit_with_parent`) and only then runs MODULE as `python -m MODULE` would
(`runpy.run_module` with `run_name="__main__"`), so that the tie holds while MODULE is still
importing: torch alone can take longer to import from a slow volume than the few seconds within
which no child may be left. This module therefore imports the standard library only.
"""

import ctypes
import os
import runpy
import signal
import sys
import threading
import time

PARENT_POLL_SECONDS = 0.5
"""How often a measured child looks for its parent."""
PARENT_GONE = 70
"""The exit code of a child that ended itself because its parent was gone."""
PARENT_VARIABLE = "EQUIPOISE_MEASUREMENT_PARENT"
"""The environment variable that gives a measured child its parent's PID
(`tools.measurement.child_environment`)."""
PR_SET_PDEATHSIG = 1
"""prctl(2)'s operation of that name (linux/prctl.h)."""


def kill_with_parent() -> None:
    """On Linux, ask the kernel to end this process when its parent ends:
    `prctl(PR_SET_PDEATHSIG, SIGKILL)`, "Set the parent-death signal of the calling process",
    "the signal that the calling process will get when its parent dies"
    (PR_SET_PDEATHSIG(2const)). "The "parent" in this case is considered to be the thread that
    created this process": every tool waits for its child in the thread that started it. It is set
    by the child itself, not by `subprocess`'s `preexec_fn`, which "is NOT SAFE to use in the
    presence of threads" (Python 3.12, subprocess), and the energy check starts its workload from
    a thread. OSError if the kernel refuses."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, ctypes.c_ulong(signal.SIGKILL), 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, f"prctl(PR_SET_PDEATHSIG): {os.strerror(error)}")


def exit_with_parent() -> None:
    """In a measured child: end this process at once when its parent is gone, whatever signal
    ended the parent, SIGKILL included, which no handler of the parent sees. The parent is the PID
    in `PARENT_VARIABLE` (by default the process that started this one).

    On Linux the kernel ends the child (`kill_with_parent`). On every system a daemon thread also
    looks for the parent every `PARENT_POLL_SECONDS` and ends the process (`os._exit`) once it was
    handed to another: "If a parent process terminates, then its "zombie" children (if any) are
    adopted by init(1), (or by the nearest "subreaper" process", wait(2), and so are its running
    ones, whose `getppid` changes. The first look comes at once, before anything else runs, since
    "If the parent thread and all ancestor subreapers have already terminated by the time of the
    PR_SET_PDEATHSIG operation, then no parent-death signal is sent to the caller"."""
    parent = int(os.environ[PARENT_VARIABLE]) if PARENT_VARIABLE in os.environ else os.getppid()
    if sys.platform == "linux":
        kill_with_parent()
    if os.getppid() != parent:
        os._exit(PARENT_GONE)

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(PARENT_POLL_SECONDS)
        os._exit(PARENT_GONE)

    threading.Thread(target=watch, daemon=True).start()


def command(module: str) -> list[str]:
    """The command that starts `module` as a measured child; its arguments follow."""
    return [sys.executable, "-m", __name__, module]


if __name__ == "__main__":
    exit_with_parent()
    sys.argv = sys.argv[1:]
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
