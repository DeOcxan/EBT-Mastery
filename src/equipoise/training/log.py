"""The JSON-lines log of a v1.1 run (design.md section 5.1; method.md section 23).

One record type per kind of line, each with every field always present (null when undefined),
under the v1.1 schema rule. The fields cover design.md section 5.1:

| design.md 5.1 | where |
|---|---|
| the configuration and the code fingerprint | `RunRecord.config`, `code_fingerprint` |
| all seeds | `RunRecord.seeds` |
| parameter counts, total and non-embedding | `RunRecord.parameters`, `non_embedding_parameters` |
| cumulative FLOPs and tokens | `StepRecord.flops`, `fresh_characters` |
| wall-clock time | `wall_seconds` of every record after the first |
| peak memory | `StepRecord.peak_memory_bytes` (source in `RunRecord.memory_source`) |
| per-chunk validation losses | `ValidationRecord.chunk_losses` |
| checkpoints at the marks, before and after the cool-down | `CheckpointRecord` |
| EBT energies and steps | `StepRecord.thinking_steps`, `energies` |
| raw samples with the full sampler settings | `SampleRecord` |

The diffusion and recurrent internals of design.md 5.1 belong to families of v1.2 and are added
with them, so that no field is always null in v1.1.
"""

import dataclasses
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

from equipoise.runtime.files import sync_path, write_atomically


class Phase(StrEnum):
    """The phase of a run: the trunk, or the cool-down branch of a mark."""

    TRUNK = "trunk"
    BRANCH = "branch"


class CheckpointReason(StrEnum):
    """Why a checkpoint was written."""

    INTERVAL = "interval"
    STOP = "stop"
    TRUNK_AT_MARK = "trunk_at_mark"
    """The trunk at the start of a mark's cool-down branch."""
    COOLED_AT_MARK = "cooled_at_mark"
    """The cooled-down checkpoint of a mark."""


class Record:
    """The base of the log records: `kind` names the record type (its KIND)."""

    KIND: ClassVar[str]

    @property
    def kind(self) -> str:
        return self.KIND


@dataclass(frozen=True)
class RunRecord(Record):
    """The first line of a log."""

    KIND: ClassVar[str] = "run"

    experiment: str
    family: str
    config: dict
    code_fingerprint: str
    torch_version: str
    data_sha256: str
    seeds: dict
    subset_size: int | None
    """Characters of the training text the run reads: the whole training split or a prefix of
    it (a trial, C5, C7, W5); None for a run that does not say."""
    batch_size: int
    """Fresh rows of one optimizer step, the effective batch."""
    device: str
    dtype: str
    gradient_clip: float
    parameters: int
    non_embedding_parameters: int
    marks: list
    """The compute marks in training FLOPs."""
    cooldown_fraction: float
    warmup_steps: int
    warmup_floor_over_ceiling: bool
    """The warm-up floor exceeds its ceiling and W is the floor, not cut (`training/warmup.py`)."""
    warmup_exempt: bool
    """A warm-up robustness run (W / 2 or 2 W), exempt from the floor and the ceiling."""
    micro_batches: int
    memory_source: str
    """What `peak_memory_bytes` measures, for example the MPS driver or the process RSS."""


@dataclass(frozen=True)
class DivergenceRecord(Record):
    """A non-finite loss, energy or gradient norm before an optimizer step, or a non-finite
    validation loss: the run stops there and is recorded as undefined; it is not resumed."""

    KIND: ClassVar[str] = "divergence"

    phase: str
    mark: int | None
    step: int
    """The optimizer step that was not taken; for a validation, the last step taken."""
    flops: int
    """The training FLOPs before that step; for a validation, after the last step taken."""
    reason: str


@dataclass(frozen=True)
class StepRecord(Record):
    """One optimizer step."""

    KIND: ClassVar[str] = "step"

    phase: str
    """"trunk" or "branch"."""
    mark: int | None
    """The index of the mark of a branch; None in the trunk."""
    step: int
    """Optimizer steps taken, this one included."""
    flops: int
    """Cumulative training FLOPs after the step."""
    fresh_characters: int
    """Cumulative characters of fresh windows (replayed rows not counted)."""
    rows: int
    """Rows of the step, replayed rows included."""
    learning_rate: float
    loss: float
    thinking_steps: int | None
    """The EBT's step count k of this optimizer step; None without thinking."""
    energies: list | None
    """The EBT's mean energy at each thinking step; None without thinking."""
    wall_seconds: float
    peak_memory_bytes: int | None


@dataclass(frozen=True)
class ValidationRecord(Record):
    """One validation; its FLOPs are not training FLOPs."""

    KIND: ClassVar[str] = "validation"

    phase: str
    mark: int | None
    step: int
    flops: int
    """Cumulative training FLOPs at the validation."""
    validation_flops: int
    chunk_losses: list
    wall_seconds: float


@dataclass(frozen=True)
class CheckpointRecord(Record):
    """One checkpoint written."""

    KIND: ClassVar[str] = "checkpoint"

    reason: str
    """"interval", "stop", "trunk_at_mark" (before the cool-down) or "cooled_at_mark"."""
    path: str
    """Relative to the run directory."""
    phase: str
    mark: int | None
    step: int
    flops: int
    """The training FLOPs actually reached."""
    wall_seconds: float


@dataclass(frozen=True)
class SampleRecord(Record):
    """One raw sample with the full sampler settings."""

    KIND: ClassVar[str] = "sample"

    step: int
    flops: int
    prompt: str
    text: str
    sampler: dict


RECORDS = {
    record.KIND: record
    for record in (
        RunRecord,
        StepRecord,
        ValidationRecord,
        CheckpointRecord,
        SampleRecord,
        DivergenceRecord,
    )
}
"""The record type of each kind of line."""


def to_line(record) -> str:
    """One JSON line of a record, its kind first; TypeError for anything but a record of
    RECORDS."""
    if type(record) not in RECORDS.values():
        raise TypeError(f"not a log record: {type(record).__name__}")
    payload = {"kind": record.KIND, **dataclasses.asdict(record)}
    return json.dumps(payload, allow_nan=False) + "\n"


def from_line(line: str):
    """The record of one line; ValueError for an unknown kind, a missing or an extra field."""
    payload: dict[str, Any] = json.loads(line)
    record = RECORDS.get(payload.pop("kind", None))
    if record is None:
        raise ValueError(f"unknown kind of log line in {line.strip()[:60]!r}")
    fields = {field.name for field in dataclasses.fields(record)}
    if set(payload) != fields:
        raise ValueError(f"{record.KIND} line has fields {sorted(payload)}, not {sorted(fields)}")
    return record(**payload)


class RunLog:
    """The log file of one run, appended to one line at a time."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, record) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as file:
            file.write(to_line(record))

    def lines(self) -> int:
        if not self.path.exists():
            return 0
        with self.path.open() as file:
            return sum(1 for _ in file)

    def first(self):
        """The first record of the log, the run record, read from its first line only."""
        with self.path.open() as file:
            return from_line(file.readline())

    def sync(self) -> None:
        """Flush the log to the storage device (`runtime.files.sync_path`)."""
        if self.path.exists():
            sync_path(self.path)

    def records(self) -> list:
        if not self.path.exists():
            return []
        return [from_line(line) for line in self.path.read_text().splitlines()]

    def truncate(self, lines: int) -> None:
        """Keep the first `lines` lines, rewritten atomically, so that a resumed run writes no
        line twice; ValueError if the log has fewer."""
        kept = self.path.read_text().splitlines(keepends=True) if self.path.exists() else []
        if len(kept) < lines:
            raise ValueError(f"{self.path} has {len(kept)} lines, the checkpoint {lines}")
        text = "".join(kept[:lines]).encode()
        write_atomically(self.path, lambda file: file.write(text))
