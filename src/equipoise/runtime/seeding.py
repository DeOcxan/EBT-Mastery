"""Seeding of every random source used by the experiments (docs/numerics.md)."""

import torch


def seed_everything(seed: int) -> None:
    """Seed torch's global random number generator on all devices.

    torch.manual_seed seeds the generators of every device. The experiments draw all other
    randomness from explicit generators created with `make_generator`; they use neither
    Python's `random` module nor NumPy's random generator.
    """
    torch.manual_seed(seed)


CPU = torch.device("cpu")


def make_generator(seed: int, device: torch.device = CPU) -> torch.Generator:
    """A generator on `device` (the CPU by default) seeded with `seed`, for one source of
    randomness."""
    return torch.Generator(device=device).manual_seed(seed)


RUN_SEED_OFFSET = 1_000_000
"""Offset of the seeds of a training run (`run_seed`)."""
EVALUATION_SEED_OFFSET = 2_000_000
"""Offset of the seeds of the evaluation of a checkpoint (inference_g3_g4.evaluation_seeds)."""
RUN_SEED_STRIDE = 1_000


def derive_seed(offset: int, source: int, seed: int) -> int:
    """Seed of random source number `source` of the run with seed `seed`, above `offset`.

    The value is offset + 1000 · source + seed. For run seeds 0–999 the values of different
    sources and runs are distinct. Raises ValueError for a run seed outside [0, 1000).
    """
    if not 0 <= seed < RUN_SEED_STRIDE:
        raise ValueError(f"run seed {seed} outside [0, {RUN_SEED_STRIDE})")
    return offset + RUN_SEED_STRIDE * source + seed


def run_seed(source: int, seed: int) -> int:
    """Seed of random source number `source` of the training run with seed `seed`.

    The value is 1 000 000 + 1000 · source + seed (`derive_seed`). For run seeds 0–999 the
    values of different sources and runs are distinct, and all lie above the fixed seeds of the
    experiments (data splits and fixed evaluation noise, all below 1 000 000).
    """
    return derive_seed(RUN_SEED_OFFSET, source, seed)


def run_seeds(sources: tuple[str, ...], seed: int) -> dict[str, int]:
    """Seed of each random source of run `seed`: `run_seed` of the source's index in
    `sources`, disjoint across sources and runs and from the fixed seeds of the experiments."""
    return {name: run_seed(index, seed) for index, name in enumerate(sources)}
