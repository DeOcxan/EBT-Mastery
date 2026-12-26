"""The Stage 1 measurements of v1.1 (design.md section 4.9): hardware and cost
measurements that fix items of the pre-registration list. None of them trains or evaluates a
model on text8 for a v1.1 outcome.

usage: python -m tools.v11_budget {measure,project,flops,latency,span-index,prefixes,metric-choice,
       discard,energy-check} OUTPUT_DIR [options]
       python -m tools.v11_budget compare-m1 A B

- `measure` (M1, `measure.py`): step time, peak memory and FLOPs per step of both families, one
  process per setting (`step.py`), an out of memory recorded as a result;
- `project` (M1b, `project.py`): the cost of every feasible choice in hours and in units of
  machine work, or on a pod in hours and dollars (`--dollars-per-hour`);
- `flops` (M5, `flops.py`): the analytic count against FlopCounterMode, per kind of step;
- `latency` (M6 and M7, `latency.py`): latency repeatability and generation cost per character;
  with `--pricing`, one timing per setting, for M1b's pricing of the evaluation;
- `metric-choice` (M12, `metric_choice.py`): the evidence for item 8's metric parameters;
- `energy-check` (item 23, `energy_check.py`): the chip's (or the GPU's) energy over idle, load
  and idle, with its checks;
- `span-index` (M8, `span_index.py`): the span index on 90 000 000 random characters;
- `prefixes` (M11, `prefixes.py`): the representativeness of the C5 prefixes;
- `discard` (`discard.py`): marks the invocations of a subcommand discarded, its records moved
  out of OUTPUT_DIR;
- `compare-m1 A B` (`compare.py`): the ratio of two M1 runs' medians per setting, within 10% or
  not, with each run's thermal levels and steady-state flags; it writes nothing.

The timing subcommands, measure, latency and energy-check, wait before their first setting for
the 1-minute load average to fall to --settle-load (1.5), for at most --settle-minutes (15), and
record the wait in command.json (`common.settle`; owner, 2026-11-30; the threshold 1.5 from
2026-12-01); on CUDA for the GPU itself to be idle (`common.settle_gpu`; owner, 2026-12-03).
They measure in a stated thermal steady state (owner, 2026-12-02): every timed setting first runs
its own workload until the coefficient of variation of its last 10 iterations is below 0.02, for
at most 30 (`tools.measurement.steady_state`), and records the thermal state at its start and
end (`machine.thermal`: the thermal pressure level on MPS, NVML's reading on CUDA); `measure`
also runs a heat soak after the wait (`heat_soak.py`), recorded in command.json.

The timing subcommands add --dry-run: the same launch path on a tiny grid, into a scratch
directory, never under results/ (owner, 2026-11-30).

OUTPUT_DIR is given explicitly, results/v1.1-stage1/<date>/ with the date of its first unit,
so that a unit resumed on a later day continues in it. Every subcommand records each invocation
in OUTPUT_DIR/command.json (argv, the code version, the start time, the code fingerprint of the
subcommand's own module, for example `tools.v11_budget.measure`, which covers exactly the code it
runs, and its platform), after refusing one of other code or another platform than the
directory's live invocations of that subcommand (`common.check_unmixed`); it writes its records
setting by setting, honours --max-hours between settings and skips the settings already
recorded, so the same command continues it (`common.py`). The command exits 0 when the
subcommand is complete, 3 when --max-hours stopped it at a resumable point, 4 when energy-check
is complete with the verdict "failed" (its record kept), and 1 on an error (`__main__.py`).
"""
