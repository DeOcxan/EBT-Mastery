"""G3 and G4 of the regression task on its final checkpoints (method.md 19).

    python -u -m equipoise.experiments.inference_g3_g4 --task regression --tier full --device cpu

Imports the shared code (`inference_g3_g4`) and the regression experiment only, so the code
fingerprint of its results changes with the regression code and the shared code, not with the
code of the other tasks.
"""

import math
from pathlib import Path

import torch
from torch import Tensor

from equipoise.config import ThinkingConfig, Tier
from equipoise.energy.energy import EnergyModel
from equipoise.energy.thinking import ThinkingLoop
from equipoise.experiments import inference_g3_g4 as core
from equipoise.experiments import regression_g2
from equipoise.inference.annealed import accept_lower_step
from equipoise.runtime.seeding import make_generator
from equipoise.tasks.regression import BRANCH_TOLERANCE, branch_distance, initial_candidates
from equipoise.tasks.regression import make_data as make_regression_data

EXPERIMENT = "inference_regression"
C3_DIVISORS = (1, 2, 4, 8, 16)
"""The (c3) inference experiment of G3: the trained α divided by these values."""
C3_MODEL = "ebt_regularized"
G3_MODELS = regression_g2.EBT_MODELS
"""Models whose inference is the thinking loop, so that a step count is defined."""
G4_MODELS = (*regression_g2.EBT_MODELS, "ibc", "ired")
"""Models with an energy of the final candidate."""
COVERAGE_MODELS = (*regression_g2.EBT_MODELS, "ired", "ibc", "mdn")
"""The models of the G4 coverage: N initial candidates (EBTs, IRED), N restarts of the
derivative-free optimizer (IBC) and N samples of the mixture (MDN)."""


def both_branch_coverage(x: Tensor, candidates: Tensor, sizes) -> list[dict]:
    """Fraction of rows whose first N candidates include one with |ŷ - √x| / √x ≤ 0.1 and one
    with |ŷ + √x| / √x ≤ 0.1 (r ≤ 0.1 on each branch, computed as `branch_distance` computes
    r); x (rows, 1), candidates (rows, M)."""
    root = x.reshape(-1, 1).sqrt()
    positive = (candidates - root).abs() / root <= BRANCH_TOLERANCE
    negative = (candidates + root).abs() / root <= BRANCH_TOLERANCE
    return [
        {
            "n": n,
            "coverage": (positive[:, :n].any(dim=1) & negative[:, :n].any(dim=1))
            .double()
            .mean()
            .item(),
        }
        for n in sizes
    ]


def accept_lower(
    model: EnergyModel, loop: ThinkingLoop, context: Tensor | None, candidate: Tensor
) -> Tensor:
    """The accept-only-lower step of method.md section 16.8, without a clamp."""
    return accept_lower_step(model, loop, context, candidate, math.inf)[0]


def fixed_step_loop(step_size: float, device: torch.device) -> ThinkingLoop:
    """A thinking loop with a fixed α, no jitter and no energy scaling (regression, 16.6)."""
    return ThinkingLoop(ThinkingConfig(step_size=step_size)).to(device)


def branch_curve(model, loop, test, init_std, seed, device, step=core.plain_step) -> dict:
    """Branch distance and on-branch fraction per step count of STEP_GRID, from the initial
    candidates of the g3_initial seed."""
    x = test.context.to(device)
    generator = make_generator(core.evaluation_seeds(seed)["g3_initial"])
    initial = initial_candidates(test, init_std, generator).to(device)
    distance, on_branch = {}, {}

    def record(k, candidate):
        r = branch_distance(x.cpu(), candidate.cpu())
        distance[k] = r.mean().item()
        on_branch[k] = (r <= BRANCH_TOLERANCE).double().mean().item()

    undefined = core.think(model, loop, x, initial, core.STEP_GRID, record, step)
    return {
        "branch_distance": core.curve(distance, undefined),
        "on_branch": core.curve(on_branch, undefined),
        "undefined_from_step": undefined,
    }


def g3_curve(setup, test, init_std: float, seed: int, device) -> dict:
    """G3 of one regression EBT on the rows `test`: branch distance and on-branch fraction per
    step count, from the same initial candidates for every step count (used by G3 on the test
    split and by G5)."""
    model, loop = setup.objective.model, setup.objective.loop
    return {
        "steps": list(core.STEP_GRID),
        **branch_curve(model, loop, test, init_std, seed, device),
    }


def regression_c3(setup, test, init_std: float, seed: int, device) -> list[dict]:
    """The (c3) inference experiment: α / d for d in C3_DIVISORS, plain gradient steps and
    accept-only-lower steps, every setting on STEP_GRID."""
    model, trained = setup.objective.model, setup.objective.loop
    alpha = trained.step_size.value()
    rows = []
    for divisor in C3_DIVISORS:
        for lower in (False, True):
            loop = fixed_step_loop(alpha / divisor, device)
            step = accept_lower if lower else core.plain_step
            row = branch_curve(model, loop, test, init_std, seed, device, step)
            rows.append(
                {
                    "divisor": divisor,
                    "step_size": alpha / divisor,
                    "accept_lower": lower,
                    "steps": list(core.STEP_GRID),
                    **row,
                }
            )
    return rows


# The G4 records of this module: the field layout is the v1.0 result schema, kept so that the
# v1.0 experiments reproduce their results exactly.
def undefined_g4(rows: int, with_energy: bool, bad: int | None, reason: str | None = None):
    """The G4 fields of a checkpoint whose values are undefined: `bad` non-finite values, or
    None with `reason` when the evaluation stopped with FloatingPointError. The fields are those
    of a defined result (`regression_g4`)."""
    sizes = core.CANDIDATE_GRID
    g4: dict = {"candidates": max(sizes), "non_finite_values": bad}
    if reason is not None:
        g4["floating_point_error"] = reason  # after non_finite_values, as in v1.0
    g4["coverage"] = [{"n": n, "coverage": None} for n in sizes]
    if with_energy:
        g4["spearman"], g4["spearman_pairs"] = None, rows
        g4["best_of_n"] = core.undefined_best_of_n(sizes)
    return g4


def regression_g4(x: Tensor, candidates: Tensor, energies: Tensor | None) -> dict:
    """Coverage and, with energies, Spearman and best-of-N; every value undefined when an
    energy or error is not finite (`core.g4_non_finite`)."""
    sizes = core.CANDIDATE_GRID
    errors = branch_distance(x, candidates)
    bad = core.g4_non_finite(candidates, errors, energies)
    if bad:
        return undefined_g4(len(errors), energies is not None, bad)
    g4: dict = {"candidates": max(sizes), "non_finite_values": bad}
    g4["coverage"] = both_branch_coverage(x, candidates, sizes)
    if energies is not None:
        g4["spearman"] = core.spearman(energies[:, 0], errors[:, 0])
        g4["spearman_pairs"] = len(errors)
        g4["best_of_n"] = core.best_of_n_summary(errors, energies, sizes)
    return g4


def evaluate(path: Path, device: torch.device, rows: int | None) -> dict:
    """G3 and G4 of one regression checkpoint on the first `rows` test rows (all for None). The
    regression task builds its data from the checkpoint's data seed."""
    setup, saved = regression_g2.restore(path, device)
    name, seed = saved["run"]["model"], saved["run"]["seed"]
    settings = regression_g2.TIERS[Tier(saved["run"]["tier"])]
    data = make_regression_data(settings.data, saved["run"]["config"]["data_seed"])
    test = data.test if rows is None else data.test.rows(slice(0, rows))
    result: dict = {"error": "branch_distance", "test_rows": len(test)}
    if name in G3_MODELS:
        result["g3"] = g3_curve(setup, test, data.init_std, seed, device)
        result["trained_thinking"] = saved["run"]["config"]["thinking"]
        result["trained_inference"] = saved["run"]["config"]["inference"]
    if name == C3_MODEL:
        result["c3"] = regression_c3(setup, test, data.init_std, seed, device)
    if name in COVERAGE_MODELS:
        seed_of_draws = core.evaluation_seeds(seed)["g4_candidates"]
        generator = make_generator(seed_of_draws, setup.draw_device)
        try:
            candidates, energies = setup.candidates(test, max(core.CANDIDATE_GRID), generator)
        except FloatingPointError as error:
            result["g4"] = undefined_g4(len(test), name in G4_MODELS, None, str(error))
        else:
            result["g4"] = regression_g4(test.context.cpu(), candidates, energies)
    return result


def _evaluate(path: Path, device: torch.device, data: None, rows: int | None) -> dict:
    """`evaluate` in the form of `core.Task.evaluate`; `data` is the None of `load_data`."""
    return evaluate(path, device, rows)


TASK = core.Task(
    name="regression",
    module=EXPERIMENT,
    experiment=regression_g2.EXPERIMENT,
    models=COVERAGE_MODELS,
    report_seeds=tuple(regression_g2.REPORT_SEEDS),
    metric="branch_distance",
    lower_is_better=True,
    results="results/regression",
    evaluate=_evaluate,
    load_data=lambda tier, directory: None,
)
