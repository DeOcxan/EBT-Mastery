"""Trained parameters of a final run, saved for inference experiments on the trained models.

A checkpoint holds the state_dict of the run's trained module (for an EBT the energy model and
the thinking loop, whose state includes the step size α), the code fingerprint, and the run's
model, tier, seed and config. The experiment that wrote it rebuilds the module from the config
and loads the state (`restore` of each experiment module).
"""

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from equipoise.results import RunResult
from equipoise.runtime.files import write_atomically_named

CHECKPOINTS = Path("checkpoints")
"""The default base directory of the checkpoints, relative to the working directory, which is
the repository root (equipoise.experiments.cli.require_repository_root)."""


def checkpoint_directory(base: Path, experiment: str, tier: str) -> Path:
    """<base>/<experiment>/<tier>; with `base` = CHECKPOINTS, checkpoints/<experiment>/<tier>
    of the working directory."""
    return base / experiment / tier


def checkpoint_path(directory: Path, model: str, seed: int) -> Path:
    return directory / f"{model}-seed{seed}.pt"


def recorded_path(path: Path) -> str:
    """`path` as written into a result file: relative to the working directory if inside it,
    otherwise absolute."""
    path, working = path.resolve(), Path.cwd().resolve()
    return (path.relative_to(working) if path.is_relative_to(working) else path).as_posix()


def save_checkpoint(path: Path, module: nn.Module, fingerprint: str, result: RunResult) -> None:
    """Write the parameters and buffers of `module` on the CPU, the fingerprint, and the model,
    tier, seed and config of `result`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: value.detach().cpu() for name, value in module.state_dict().items()}
    run = {
        "experiment": result.experiment,
        "model": result.model,
        "tier": result.tier,
        "seed": result.seed,
        "config": result.config,
    }
    run = json.loads(json.dumps(run))  # plain values only, e.g. enums as their strings
    payload = {"state_dict": state, "code_fingerprint": fingerprint, "run": run}
    write_atomically_named(path, lambda target: torch.save(payload, target))


def load_checkpoint(path: Path) -> dict[str, Any]:
    """The saved dictionary: state_dict, code_fingerprint and run (tensors and plain values;
    loading runs no stored code)."""
    return torch.load(path, map_location="cpu", weights_only=True)


def restore_modules(saved: dict[str, Any], model: nn.Module, loop: nn.Module | None) -> None:
    """Load the state of a loaded checkpoint into `model` alone (`loop` None) or into the model
    and its thinking loop, saved together as nn.ModuleList([model, loop])."""
    target = model if loop is None else nn.ModuleList([model, loop])
    target.load_state_dict(saved["state_dict"])


def checkpoint_fingerprint(path: Path) -> str | None:
    """The code fingerprint stored in the checkpoint at `path`, or None if there is no file."""
    return load_checkpoint(path)["code_fingerprint"] if path.exists() else None
