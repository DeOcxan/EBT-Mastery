"""The command line shared by the experiments, the rule for their paths, and the root check.

Every experiment parses its command line with `experiment_parser` and takes the directories of
its results and checkpoints from `run_paths`. Every path is relative to the working directory,
which must be the repository root (`require_repository_root`); no path is derived from the
location of the source files.

- Without --output, the results go to results/<the experiment's directory>/<tier> and the
  checkpoints to checkpoints/<experiment>/<tier>.
- With --output DIR, the results go to DIR and the checkpoints to DIR/checkpoints.
- --checkpoints DIR sets the checkpoint directory in both cases.

A training experiment writes its checkpoints there; an inference experiment reads them from there.
"""

import argparse
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from equipoise.checkpoints import CHECKPOINTS, checkpoint_directory
from equipoise.config import Tier
from equipoise.experiments.runner import REPLACE_HELP, REUSE_HELP
from equipoise.runtime.device import DEVICES

V1_0_DEVICES = ("cpu", "mps")
"""The devices of the v1.0 experiments, which stay on the CPU and MPS: results are not guaranteed
reproducible across platforms, so v1.0 is not rerun on CUDA (method.md section 26.12)."""
V1_1_DEVICES = ("cpu", "cuda")
"""The devices of the v1.1 text8 experiments and of the Stage 1 measurements: v1.1 runs on CUDA
only (owner, 2026-12-31; method.md section 26.12); the CPU serves the tests and the computations
that do not depend on the machine."""

PROJECT = "equipoise-lm"
"""The project name in the pyproject.toml of the repository root."""


def require_repository_root(directory: Path | None = None) -> Path:
    """`directory` (by default the working directory) if it is the repository root, that is, if
    it holds a pyproject.toml whose project name is PROJECT.

    Otherwise raises SystemExit with a message that names the directory and the expected root;
    a pyproject.toml that is not valid TOML is reported with the parser's message. Every
    experiment calls it, and every tool under tools/ except text_step_measurement, which reads
    and writes no file, before they read or write anything.
    """
    directory = (Path.cwd() if directory is None else directory).resolve()
    pyproject = directory / "pyproject.toml"
    name = None
    if pyproject.is_file():
        try:
            name = tomllib.loads(pyproject.read_text()).get("project", {}).get("name")
        except tomllib.TOMLDecodeError as error:
            raise SystemExit(f"{pyproject} is not valid TOML: {error}") from error
    if name != PROJECT:
        raise SystemExit(
            f"the working directory {directory} is not the repository root; run from the "
            f"repository root, the directory whose pyproject.toml names the project {PROJECT}"
        )
    return directory


def experiment_parser(
    name: str,
    description: str,
    models: Sequence[str] | None = None,
    devices: Sequence[str] = V1_0_DEVICES,
) -> argparse.ArgumentParser:
    """The options shared by every experiment: --tier, --device (one of `devices`, the v1.0
    devices unless given), --output, --checkpoints, --data, --reuse-stale, --replace-other-code,
    --seeds and --models (restricted to `models` if given). `name` is the experiment's module in
    equipoise.experiments. Options left out are None, and each experiment applies its own
    defaults."""
    parser = argparse.ArgumentParser(
        prog=f"python -m equipoise.experiments.{name}", description=description
    )
    parser.add_argument("--tier", choices=[tier.value for tier in Tier], required=True)
    if not set(devices) <= set(DEVICES):
        raise ValueError(f"devices {list(devices)} outside {list(DEVICES)}")
    parser.add_argument("--device", choices=list(devices), required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="directory of the results (default: under results/); checkpoints go to "
        "OUTPUT/checkpoints unless --checkpoints is given",
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=None,
        help="directory of the checkpoints (default: OUTPUT/checkpoints with --output, "
        "otherwise checkpoints/<experiment>/<tier>)",
    )
    parser.add_argument(
        "--data", type=Path, default=None, help="data directory (default: the task's, under data/)"
    )
    parser.add_argument("--reuse-stale", action="store_true", help=REUSE_HELP)
    parser.add_argument("--replace-other-code", action="store_true", help=REPLACE_HELP)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="seeds of the final runs or of the evaluated checkpoints (default: the reported "
        "seeds)",
    )
    parser.add_argument("--models", nargs="+", choices=models, default=None)
    return parser


RUNNER_STAGES = ("search", "final", "all")
"""The stages of the v1.0 training experiments: the search, the final runs, or both."""


def add_stage(parser: argparse.ArgumentParser, choices: Sequence[str], default: str | None) -> None:
    """The --stage option, with the experiment's stages; required when `default` is None."""
    parser.add_argument("--stage", choices=list(choices), default=default, required=default is None)


def add_max_hours(parser: argparse.ArgumentParser) -> None:
    """The --max-hours option of the v1.1 stages: stop at the next resumable point once the
    invocation has run this long (`EngineSettings.max_seconds`; one unit of machine work fits
    in about 7 hours)."""
    parser.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="stop at a resumable point after this many hours; the same command continues",
    )


@dataclass(frozen=True)
class RunPaths:
    """Where one run of an experiment writes its results and writes or reads its checkpoints."""

    results: Path
    checkpoints: Path


def run_paths(args: argparse.Namespace, experiment: str, results: Path) -> RunPaths:
    """The paths of a run with the parsed `args` (--tier, --output, --checkpoints).

    `experiment` names the checkpoint directory (checkpoints/<experiment>/<tier>, for an
    inference experiment the training experiment whose checkpoints it reads) and `results` the
    experiment's directory under results/ (for example results/text/lm); see the module
    docstring for the rule.
    """
    if args.output is None:
        output = results / args.tier
        default = checkpoint_directory(CHECKPOINTS, experiment, args.tier)
    else:
        output, default = args.output, args.output / "checkpoints"
    return RunPaths(output, args.checkpoints if args.checkpoints is not None else default)
