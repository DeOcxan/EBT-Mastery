"""The result records of the list-fixing pilot of `text8_pilot` (method.md section 23.7), in the
form of `records_v11`: one record type per result kind, each ending with its `Stamp`.

They are apart from the training records so that the fingerprint of `text8_lm`, which imports
`records_v11` only, does not cover them: a change of a pilot record changes the fingerprints of
the pilot (and of the report) only. Importing this module registers its kinds
(`records_v11.register`), so that `read_any` reads them.
"""

from dataclasses import dataclass
from typing import ClassVar

from equipoise.experiments.records_v11 import ResultRecord, register


@dataclass(frozen=True)
class PilotRun(ResultRecord):
    """One pilot run, kept only inside the sealed directory and its archive."""

    KIND: ClassVar[str] = "pilot_run"

    family: str
    seed: int
    diverged: bool
    """The run diverged (`RunDivergedError`): every value null and no curve."""
    metrics: dict
    """The value of each pilot metric; null where undefined."""
    trunk_curve: list
    """[FLOPs, validation BPC] of the trunk's validations (without the cool-down)."""
    cooled_curve: list
    """The trunk's validations up to the start of the cool-down, then the cooled-down endpoint."""
    entropy_curve: list
    """For each temperature of the grid: {temperature, entropy, and each sample metric}."""
    candidate: dict
    """The family's tuned choice the run trained with."""
    runtime: dict
    """The run's environment, device and wall-clock time (`text8_setup.runtime`)."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class PilotReport(ResultRecord):
    """`pilot.json`: the pilot's pooled outputs, written outside the sealed directory. Every
    number is pooled over all runs of both families without labels (design.md section 4.9,
    item 28)."""

    KIND: ClassVar[str] = "pilot_report"

    runs: int
    seeds: list
    """The pilot seeds; the run set is every family with each of them."""
    families: list
    """The families of the run set, in the order they ran."""
    metrics: dict
    """Per metric: the blinded pooled standard deviation and the runs it pools."""
    late_curve_noise: dict
    """For the trunk curve ("without_cooldown") and the curve ending at the cooled-down
    endpoint ("with_cooldown"): per window, the blinded pooled standard deviation of the
    statistic of the "not converged" rule (M3)."""
    entropy_curve: list
    """For each temperature of the grid, every quantity's mean and blinded pooled standard
    deviation over all runs (M4)."""
    parameters: dict
    """The total and non-embedding parameters of both families and their ratio (design.md
    section 4.1; `ParameterCheck`)."""
    archive_sha256: str
    archive_bytes: int
    script_sha256: str
    """The SHA-256 of the file `experiments/text8_pilot.py`."""
    training_fingerprint: str
    """The code fingerprint of the `tune` records whose choices the pilot ran on (with
    --reuse-stale, possibly not the current training code's): a stage that reads the test split
    runs only after a pilot of the same choices (`text8_common.check_pilot_report`; design.md
    section 4.9, item 28, the D-order)."""
    candidates: dict
    """The tuned candidate of each family the pilot ran on, by family."""
    runtime: dict
    """The environment and the device the pilot ran on (`text8_setup.runtime`, wall-clock
    seconds null): a stage that reads the test split runs on the same platform
    (`text8_common.check_pilot_report`)."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


register(PilotRun, PilotReport)
