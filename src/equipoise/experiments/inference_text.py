"""G3 and G4 of the character-level language model on its final checkpoints (method.md 19).

    python -u -m equipoise.experiments.inference_g3_g4 --task text --tier full --device mps

Imports the shared code (`inference_g3_g4`) and the text experiment only, so the code
fingerprint of its results changes with the text code and the shared code, not with the code
of the other tasks. Only the EBT is evaluated: the transformer has no thinking loop.
"""

import math
from pathlib import Path

import torch
from torch import Tensor

from equipoise.config import Tier
from equipoise.data.batch import Batch
from equipoise.experiments import inference_g3_g4 as core
from equipoise.experiments import text_lm
from equipoise.inference.likelihood import log_probabilities, negative_log_likelihood
from equipoise.runtime.seeding import make_generator
from equipoise.tasks.text import load_data

EXPERIMENT = "inference_text"


def position_bits(logits: Tensor, target: Tensor) -> Tensor:
    """Cross-entropy in bits of every position, (B, S)."""
    nats = negative_log_likelihood(log_probabilities(logits), target)
    return nats / math.log(2)


def g3_curve(model, loop, rows: Batch, batch: int, seed: int, device: torch.device) -> dict:
    """G3 of one text EBT on `rows`: BPC over every position per step count of STEP_GRID, from
    N(0, 1) initial logits of the g3_initial seed (used by G3 on the test split and by G5)."""
    vocabulary = model.config.vocabulary
    generator = make_generator(core.evaluation_seeds(seed)["g3_initial"])
    bits = {k: 0.0 for k in core.STEP_GRID}
    undefined = None
    for start in range(0, len(rows), batch):
        part = rows.rows(slice(start, start + batch))
        context, target = part.context.to(device), part.target

        def record(k, candidate, target=target):
            bits[k] += position_bits(candidate.cpu(), target).sum().item()

        count_rows, length = context.shape
        initial = text_lm.initial_logits(count_rows, length, vocabulary, generator).to(device)
        stop = core.think(model, loop, context, initial, core.STEP_GRID, record)
        if stop is not None:
            undefined = stop if undefined is None else min(undefined, stop)
    positions = rows.target.numel()
    bpc = {k: bits[k] / positions for k in core.STEP_GRID}
    return {
        "steps": list(core.STEP_GRID),
        "bpc": core.curve(bpc, undefined),
        "undefined_from_step": undefined,
    }


def evaluate(path: Path, device: torch.device, data, rows: int | None) -> dict:
    model, loop, saved = text_lm.restore(path, device)
    seed = saved["run"]["seed"]
    settings = text_lm.TIERS[Tier(saved["run"]["tier"])]
    test = data.test if rows is None else data.test.rows(slice(0, rows))
    vocabulary = model.config.vocabulary
    batch = settings.eval_batch
    g3 = g3_curve(model, loop, test, batch, seed, device)
    positions = test.target.numel()

    # G4: 32 candidates per window, the evaluated inference (4 steps), per position. The field
    # layout of the G4 record is the v1.0 result schema, kept so that the v1.0 experiments
    # reproduce their results exactly.
    generator = make_generator(core.evaluation_seeds(seed)["g4_candidates"])
    count = max(core.CANDIDATE_GRID)
    errors, energies = [], []
    g4: dict | None = None
    try:
        for start in range(0, len(test), batch):
            part = test.rows(slice(start, start + batch))
            context, target = part.context.to(device), part.target
            count_rows, length = context.shape

            def from_logits(context=context, count_rows=count_rows, length=length):
                initial = text_lm.initial_logits(count_rows, length, vocabulary, generator)
                return loop.infer(
                    model, context, initial.to(device), text_lm.INFERENCE, None, final_energy=True
                )

            row_errors, row_energies = core.collect_candidates(
                count,
                from_logits,
                lambda candidate, target=target: position_bits(candidate.cpu(), target).flatten(),
                lambda energy: energy.cpu().double().flatten(),
            )
            errors.append(row_errors)
            energies.append(row_energies)
    except FloatingPointError as error:
        g4 = {"non_finite_values": None, "floating_point_error": str(error)}
    else:
        errors, energies = torch.cat(errors), torch.cat(energies)
        bad = core.g4_non_finite(errors, energies)
        if bad:
            g4 = {"non_finite_values": bad}
    # The same fields in every case: undefined values, with the count of non-finite values
    # where it can be made (None when the evaluation stopped).
    if g4 is not None:
        g4 = {
            "candidates": count,
            **g4,
            "spearman": None,
            "spearman_pairs": positions,
            "best_of_n": core.undefined_best_of_n(core.CANDIDATE_GRID),
        }
    else:
        g4 = {
            "candidates": count,
            "non_finite_values": bad,
            "spearman": core.spearman(energies[:, 0], errors[:, 0]),
            "spearman_pairs": len(errors),
            "best_of_n": core.best_of_n_summary(errors, energies, core.CANDIDATE_GRID),
        }
    return {
        "error": "bits per character of each position",
        "test_rows": len(test),
        "g3": g3,
        "g4": g4,
        "trained_thinking": saved["run"]["config"]["thinking"],
        "trained_inference": saved["run"]["config"]["inference"],
    }


def load(tier: Tier, directory: Path | None):
    return load_data(directory or text_lm.DATA, text_lm.TIERS[tier].sequence_length)


TASK = core.Task(
    name="text",
    module=EXPERIMENT,
    experiment=text_lm.EXPERIMENT,
    models=("ebt",),
    report_seeds=tuple(text_lm.REPORT_SEEDS),
    metric="bpc",
    lower_is_better=True,
    results="results/text",
    evaluate=evaluate,
    load_data=load,
)
