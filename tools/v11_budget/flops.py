"""M5: the analytic FLOP count against the measured one, per kind of step, at the M1 sizes
(Stage 1, M5; design.md section 4.9, item 4; owner, 2026-11-28).

Only this project's rule is measured: the analytic count of executed matrix products
(`compute/flops.py`) must equal `torch.utils.flop_counter.FlopCounterMode` exactly
(`flops.measured_flops`), on the CPU in float64, for each family built as a v1.1 run builds it:

- autoregressive: the forward pass and the training step (the objective's loss and backward);
- EBT: the forward pass (one energy evaluation), the inference step (the products of an
  input-gradient-only step), the second-order step (a training call of k = 1), and the training
  call of the objective at k = 2, 3 and 4, without and with replayed rows: the first call of a
  run, whose buffer is empty, over B rows, and the call after one step, over the extended batch
  of B + ⌊0.5 B⌋ rows (B ≥ 2).

The D.5 convention of [EBT] (20N × k per observed token per call of k thinking steps,
`flops.paper_convention` on the k × rows × length thinking tokens; design.md section 4.9, item 4,
fixed 2026-11-28) is a formula over N, not a count of executed products: it is computed and
written beside each training call, not measured. Each (size, family) is a setting, written whole
(flops.jsonl); flops.md is regenerated from flops.jsonl (`markdown`). A count that differs is
an error in a formula (item 4): it is recorded, flops.md says "not equal", and the tool exits
with 1.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from equipoise.compute import flops
from equipoise.compute.cost import non_embedding_parameter_count
from equipoise.config import HEAD_WIDTH, Family, InferenceConfig, TextTransformerConfig
from equipoise.experiments.protocol_config import S2_THINKING
from equipoise.experiments.units import Deadline
from equipoise.runtime.files import write_atomically
from equipoise.runtime.seeding import make_generator, seed_everything
from equipoise.tasks.families import ADAPTERS
from equipoise.training.accumulate import backward_share, micro_parts
from tools.report_common import number
from tools.v11_budget.common import append_lines, read_lines, run_settings, sizes
from tools.v11_budget.measure import SIZES, STEPS
from tools.v11_budget.step import CANDIDATE, random_batch

RECORDS, TABLE = "flops.jsonl", "flops.md"


def call(objective, batch, generator):
    """The prepared training call of `batch` (every random draw made first) and a function
    running its loss and backward pass, which returns the parts (for the replay buffer)."""
    prepared = objective.prepare(batch, generator)

    def run() -> list:
        parts = list(micro_parts(objective, prepared, 1))
        for part in parts:
            backward_share(part.loss, 1.0)
        return parts

    return prepared, run


def ebt_passes(built, model, thinking, batch, rows: int, length: int, vocabulary: int) -> list:
    """The analytic and measured counts of the EBT's forward pass and inference step."""
    initial = torch.randn(rows, length, vocabulary, dtype=torch.float64)

    def forward() -> None:
        with torch.no_grad():
            built.model.energy(batch.context, built.model.encode_candidate(initial.softmax(-1)))

    def inference() -> None:
        built.loop.infer(built.model, batch.context, initial, InferenceConfig(steps=1))

    return [
        (
            kind,
            flops.ebt_step_flops(kind, model, rows, length, thinking),
            flops.measured_flops(step),
        )
        for kind, step in (("forward", forward), ("input_gradient", inference))
    ]


def measure_family(args, size: tuple[int, int], family: Family) -> list[dict]:
    """Every kind of `family` at `size`: analytic and measured counts, and D.5 for the EBT's
    training calls."""
    dim, depth = size
    adapter = ADAPTERS[family]
    model = TextTransformerConfig(args.vocabulary, dim, depth, head_width=args.head_width)
    length, rows = args.context, args.rows
    setting = f"{dim}x{depth} S{length} B{rows} {family}"
    records = []

    def record(kind, steps, replay, measured_rows, analytic, measured, d5=None):
        records.append(
            {
                "setting": setting,
                "family": str(family),
                "dim": dim,
                "depth": depth,
                "seq": length,
                "kind": kind,
                "steps": steps,
                "replay": replay,
                "rows": measured_rows,
                "analytic": analytic,
                "measured": measured,
                "equal": analytic == measured,
                "paper_convention": d5,
            }
        )

    seed_everything(0)
    generator = make_generator(1)
    batch = random_batch(rows, length, args.vocabulary, generator, torch.device("cpu"))
    if family is Family.AUTOREGRESSIVE:
        config = adapter.family_config(model, S2_THINKING, rows, CANDIDATE)
        built = adapter.build(config, 0, torch.device("cpu"))

        def forward() -> None:
            with torch.no_grad():
                built.model(batch.context)

        analytic = flops.autoregressive_step_flops("forward", model, rows, length)
        record("forward", None, None, rows, analytic, flops.measured_flops(forward))
        prepared, run = call(built.objective, batch, make_generator(2))
        counted_rows = prepared.rows
        counter = adapter.step_counter(config, length)
        record(
            "training",
            None,
            None,
            counted_rows,
            counter(counted_rows, None),
            flops.measured_flops(run),
        )
        return records
    parameters = None
    for steps in (1, *args.steps):
        thinking = replace(S2_THINKING, steps_min=steps, steps_max=steps)
        for replay in (False, True):
            config = adapter.family_config(model, thinking, rows, CANDIDATE)
            built = adapter.build(config, 0, torch.device("cpu"))
            objective, noise = built.objective, make_generator(2)
            if parameters is None:
                parameters = non_embedding_parameter_count(
                    objective.module, adapter.embedding_parameters(built)
                )
                for kind, analytic, measured in ebt_passes(
                    built, model, thinking, batch, rows, length, args.vocabulary
                ):
                    record(kind, None, None, rows, analytic, measured)
            if replay:
                prepared, run = call(objective, batch, noise)
                objective.complete(prepared, run())
            prepared, run = call(objective, batch, noise)
            counter = adapter.step_counter(config, length)
            record(
                "second_order" if steps == 1 else "training_call",
                steps,
                replay,
                prepared.rows,
                counter(prepared.rows, prepared.steps),
                flops.measured_flops(run),
                flops.paper_convention(parameters, steps * prepared.rows * length),
            )
    return records


def markdown(records: list[dict]) -> str:
    """flops.md from the records of flops.jsonl."""
    lines = [
        "# M5: the analytic FLOP count against FlopCounterMode (design.md section 4.9, item 4)",
        "",
        "The analytic count of executed matrix products must equal the measured count exactly. "
        "D.5 is the convention of [EBT] Appendix D.5 (20N × k per observed token per call of k "
        "thinking steps), a formula over N, computed, not measured.",
        "",
        "| setting | kind | k | replay | rows | analytic | measured | equal | D.5 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        lines.append(
            f"| {r['setting']} | {r['kind']} | {'' if r['steps'] is None else r['steps']} | "
            f"{'' if r['replay'] is None else ('yes' if r['replay'] else 'no')} | "
            f"{number(r['rows'], 'count')} | {number(r['analytic'], 'count')} | "
            f"{number(r['measured'], 'count')} | {'equal' if r['equal'] else 'not equal'} | "
            f"{'' if r['paper_convention'] is None else number(r['paper_convention'], 'count')} |"
        )
    unequal = sum(not r["equal"] for r in records)
    lines += ["", f"Not equal: {number(unequal, 'count')} of {number(len(records), 'count')}.", ""]
    return "\n".join(lines)


def write_table(out: Path) -> bool:
    """flops.md from flops.jsonl; whether every count is equal."""
    records = read_lines(out / RECORDS)
    text = markdown(records)
    write_atomically(out / TABLE, lambda file: file.write(text.encode()))
    return all(r["equal"] for r in records)


def run(args: argparse.Namespace) -> bool:
    """Every (size, family) setting in float64, the default dtype restored afterwards."""
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        return measure_settings(args)
    finally:
        torch.set_default_dtype(default)


def measure_settings(args: argparse.Namespace) -> bool:
    out = args.output
    done = {r["setting"] for r in read_lines(out / RECORDS)}

    def setting(size, family):
        name = f"{size[0]}x{size[1]} S{args.context} B{args.rows} {family}"
        return name, lambda: append_lines(out / RECORDS, measure_family(args, size, family))

    complete = run_settings(
        (setting(size, family) for size in sizes(args.sizes) for family in Family),
        done,
        Deadline(args.max_hours),
    )
    if not write_table(out):
        raise SystemExit(f"error: an analytic count differs from the measured one ({out / TABLE})")
    return complete


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sizes", nargs="+", default=list(SIZES), help="DIMxDEPTH")
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--rows", type=int, default=2, help="fresh rows B, at least 2")
    parser.add_argument("--steps", type=int, nargs="+", default=list(STEPS))
    parser.add_argument("--vocabulary", type=int, default=27)
    parser.add_argument("--head-width", type=int, default=HEAD_WIDTH)
