"""The result records of the v1.1 text8 stages (method.md section 23.7).

One record type per result kind, every field always present (null when undefined), and no field
that is the same in every record of its kind (the tier and the stage are in the path). Each
record ends with its `Stamp`: the code fingerprint that wrote it, the SHA-256 of its data, the
protocol values it depends on (`ProtocolConfig.values`, `EvaluationConfig.values`) and the
SHA-256 of each protocol data file they come from. A record is reused only when its code, its
values, its platform and its candidate are the current ones (`reusable`): a rerun skips such a
record, refuses one written by other code or with other values (`check_other_code`) and one
made on another platform or with another candidate (`reusable`); a stage that reads another
stage's records refuses one with other values, naming each field (`checked_record`). The file
SHA-256 is for traceability only, never a check. `RunResult` stays the record of the v1.0
experiments.
"""

import dataclasses
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from equipoise.experiments.protocol_files import describe, differing
from equipoise.experiments.runner import Provenance, StaleResultsError, refuse_replacing
from equipoise.results import read_json, write_json
from equipoise.runtime.device import platform_differences, platform_identity


@dataclass(frozen=True)
class Stamp:
    """What every record of a stage carries after its result, in this order."""

    code_fingerprint: str
    data_sha256: str
    protocol: dict
    """The protocol values the record depends on, by field, in the form of the protocol files."""
    protocol_sha256: dict
    """The SHA-256 of the protocol data file of each configuration the values come from
    ("training", and "evaluation" for the pilot and the evaluation stages); null for the fast
    tier, whose test values are in code. For traceability only."""

    def fields(self) -> tuple:
        return (self.code_fingerprint, self.data_sha256, self.protocol, self.protocol_sha256)


class ResultRecord:
    """The base of the records: `KIND` names the record type in its file."""

    KIND: ClassVar[str]
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class TrialResult(ResultRecord):
    """One trial of `tune`: a candidate trained with each seed of the trial to the scoring
    mark and scored by validation BPC."""

    KIND: ClassVar[str] = "trial"

    family: str
    trial: int
    """Its index in the order the trials were run."""
    candidate: dict
    edge_rule: bool
    """Taken from the edge-rule reserve (design.md section 4.3)."""
    seeds: list
    validation_bpc: list
    """The validation BPC of each seed at the scoring mark; null for a seed that diverged."""
    score: float | None
    """The mean of `validation_bpc`; null if any seed diverged (it then ranks last)."""
    flops_reached: list
    """The training FLOPs each seed reached at the scoring mark."""
    runtime: dict
    """The run's environment and wall-clock time (`text8_setup.runtime`): machine, OS, device,
    Python, torch and NumPy versions, and the wall-clock seconds of
    each seed's run (null where unknown)."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class TuningChoice(ResultRecord):
    """The outcome of `tune` for one family."""

    KIND: ClassVar[str] = "tuning_choice"

    family: str
    budget: int
    """The total of trials, the reserve included, equal for every family."""
    reserve: int
    trials_spent: int
    edge_trials_spent: int
    chosen: dict
    chosen_trial: int
    scores: list
    """The score of every trial, in the order run."""
    warmup: dict
    """The common W, checked by the rule of `training/warmup.py`: its floor, its ceiling and the
    smallest mark it was decided at (`WarmupDecision`). Every later training stage trains with
    this W, decided over the same marks (design.md section 4.9, item 7)."""
    warmup_marks: list
    """The marks W was decided over: the marks and the scoring mark
    (`ProtocolConfig.warmup_marks`)."""
    runtime: dict
    """The environment and the device the choice was made on (`text8_setup.runtime`, wall-clock
    seconds null): every later stage runs on the same platform (`text8_common.read_choices`)."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class MarkResult(ResultRecord):
    """A cooled-down checkpoint of a `final` run, evaluated on the validation and test splits
    at the evaluated inference (for the EBT 4 steps, design.md section 4.9, item 10)."""

    KIND: ClassVar[str] = "mark"

    family: str
    seed: int
    candidate: dict
    mark: int
    mark_flops: int
    flops_reached: int
    machine_flops: int
    """The run's machine FLOPs up to this mark: its trunk to this mark's trunk point plus every
    cool-down branch so far, this one included (`compute.flops.total_flops`); at a run's last
    mark the whole run's cost, the separate number of design.md section 4.9, item 4."""
    optimizer_steps: int
    fresh_characters: int
    """Characters of the fresh windows trained on up to the mark (replayed rows not counted)."""
    flops_without_replay: int
    """The training FLOPs reached with every step counted on its fresh rows only (the "replayed
    rows not counted" sensitivity, method.md section 22.5)."""
    replayed_characters: int
    """Characters of the replayed rows trained on; with `fresh_characters`, the tokens of the
    D.5 convention (`compute.flops.paper_convention`)."""
    validation_bpc: float
    test_bpc: float
    bpc_label: str
    validation_curve: list
    """The run's validation curve ending at this mark's cooled-down endpoint, [FLOPs, BPC] pairs:
    the trunk's validations up to the mark's trunk point, then the branch's validation at the
    mark; what the "not converged" rule reads (design.md section 4.9, item 18)."""
    runtime: dict
    """The run's environment and wall-clock time (`text8_setup.runtime`): machine, OS, device,
    Python, torch and NumPy versions, and the run's wall-clock seconds."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class RobustnessResult(ResultRecord):
    """A warm-up robustness run at W / 2 or 2 W to the smallest mark (design.md section 4.9,
    item 7), exempt from the warm-up rule (`warmup_exempt` in its run record)."""

    KIND: ClassVar[str] = "warmup_robustness"

    family: str
    seed: int
    warmup_steps: int
    """The warm-up of the run: ⌊factor · W⌋ steps."""
    warmup_factor: float
    """0.5 or 2: the warm-up as a multiple of the common W."""
    common_warmup_steps: int
    """The common W it is a multiple of."""
    mark_flops: int
    flops_reached: int
    validation_bpc: float
    test_bpc: float
    bpc_label: str
    candidate: dict
    """The candidate the run trained with (its tuned choice, with C7's learning rate); a record
    is reused only for the same candidate (`reusable`)."""
    runtime: dict
    """The run's environment and wall-clock time (`text8_setup.runtime`): machine, OS, device,
    Python, torch and NumPy versions, and the run's wall-clock seconds."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class ParameterCheck(ResultRecord):
    """The parameters of both families at the protocol's size, checked once per protocol
    before a training stage (design.md section 4.1: equal within ±5%; N of [Kaplan] section 2.1
    stated)."""

    KIND: ClassVar[str] = "parameter_check"

    autoregressive_parameters: int
    autoregressive_non_embedding_parameters: int
    ebt_parameters: int
    ebt_non_embedding_parameters: int
    ratio: float
    """EBT over autoregressive total parameters."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class DivergedRun(ResultRecord):
    """A confirmatory run that met a non-finite value (method.md section 23.4), written where
    its result records would be, so that a report counts it."""

    KIND: ClassVar[str] = "diverged_run"

    stage: str
    family: str
    seed: int
    setting: dict
    """The candidate, with the stage's own setting (warm-up, subset, component)."""
    step: int
    """The optimizer step that was not taken (for a validation, the last step taken)."""
    flops_before: int
    reason: str
    marks_reached: list
    """The records of the cooled-down marks reached before the divergence, relative to the
    stage's results."""
    candidate: dict
    """The candidate the run trained with (its tuned choice, with C7's learning rate); a record
    is reused only for the same candidate (`reusable`)."""
    runtime: dict
    """The run's environment and wall-clock time (`text8_setup.runtime`): machine, OS, device,
    Python, torch and NumPy versions, and the run's wall-clock seconds."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class SubsetResult(ResultRecord):
    """C5: a cooled-down mark of a run on a prefix of the training split (design.md section
    4.9, item 15); for the full split, the `final` run's mark, read from its record."""

    KIND: ClassVar[str] = "subset_mark"

    family: str
    seed: int
    subset_size: int
    mark_flops: int
    flops_reached: int
    machine_flops: int
    """The run's machine FLOPs up to this mark: its trunk to this mark's trunk point plus every
    cool-down branch so far, this one included (`compute.flops.total_flops`); at a run's last
    mark the whole run's cost, the separate number of design.md section 4.9, item 4."""
    validation_bpc: float
    test_bpc: float
    bpc_label: str
    source: str
    """Where the values come from: for a prefix the run directory, relative to the checkpoints;
    for the whole training split the `final` record, relative to the results."""
    candidate: dict
    """The candidate the run trained with (its tuned choice, with C7's learning rate); a record
    is reused only for the same candidate (`reusable`)."""
    runtime: dict
    """The run's environment and wall-clock time (`text8_setup.runtime`): machine, OS, device,
    Python, torch and NumPy versions, and the run's wall-clock seconds."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class C7Result(ResultRecord):
    """C7: one run at a multiple of the family's tuned learning rate (design.md section 5); a
    divergence is a result, recorded here."""

    KIND: ClassVar[str] = "c7"

    family: str
    seed: int
    lr_multiplier: float
    learning_rate: float
    mark_flops: int
    flops_reached: int | None
    diverged: bool
    divergence_step: int | None
    divergence_flops: int | None
    """The training FLOPs before the step that diverged."""
    divergence_reason: str | None
    validation_bpc: float | None
    test_bpc: float | None
    bpc_label: str | None
    """The label of the BPC (null for a run that diverged before the mark)."""
    candidate: dict
    """The candidate the run trained with (its tuned choice, with C7's learning rate); a record
    is reused only for the same candidate (`reusable`)."""
    runtime: dict
    """The run's environment and wall-clock time (`text8_setup.runtime`): machine, OS, device,
    Python, torch and NumPy versions, and the run's wall-clock seconds."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class C7Initial(ResultRecord):
    """C7: a family's model at a seed as initialized, before any step, evaluated once on the
    validation and test splits at the evaluated inference: ℓ0 of the learning-rate sensitivity
    (design.md section 4.9, item 17; `statistics.summaries.lr_sensitivity`). Every learning rate
    of the grid starts from this model, since the initialization depends on the seed and not on
    the learning rate."""

    KIND: ClassVar[str] = "c7_initial"

    family: str
    seed: int
    validation_bpc: float
    test_bpc: float
    bpc_label: str
    candidate: dict
    """The family's tuned choice the model is built with."""
    runtime: dict
    """The environment and the device it was evaluated on (`text8_setup.runtime`), with no
    wall-clock seconds (null): nothing was trained."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class AblationResult(ResultRecord):
    """W5: one run of a family with one training component changed (design.md section 4.9,
    item 21)."""

    KIND: ClassVar[str] = "ablation"

    family: str
    component: str
    seed: int
    mark_flops: int
    flops_reached: int
    validation_bpc: float
    test_bpc: float
    bpc_label: str
    candidate: dict
    """The candidate the run trained with (its tuned choice, with C7's learning rate); a record
    is reused only for the same candidate (`reusable`)."""
    runtime: dict
    """The run's environment and wall-clock time (`text8_setup.runtime`): machine, OS, device,
    Python, torch and NumPy versions, and the run's wall-clock seconds."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


RECORDS: dict[str, type[ResultRecord]] = {}
"""Every record type by its kind, filled by `register`: the training records below, and the
evaluation and pilot records when their modules (`records_evaluation`, `records_pilot`) are
imported. Those modules are imported only by the code that writes or reads them, never by the
training code, so that a change of an evaluation or a pilot record changes the fingerprints of
the evaluation and the pilot only (method.md section 23.7)."""


def register(*kinds: type[ResultRecord]) -> None:
    """Add `kinds` to `RECORDS`; ValueError for a kind already registered by another type."""
    for kind in kinds:
        if RECORDS.setdefault(kind.KIND, kind) is not kind:
            raise ValueError(f"two record types of the kind {kind.KIND!r}")


register(
    TrialResult, TuningChoice, MarkResult, RobustnessResult, ParameterCheck, DivergedRun,
    SubsetResult, C7Result, C7Initial, AblationResult,
)  # fmt: skip


def write_record(path: Path, record: ResultRecord) -> None:
    """Write `record` with its kind (`results.write_json`: sorted keys, atomic)."""
    write_json(path, {"kind": record.KIND, **dataclasses.asdict(record)})


def read_record[R: ResultRecord](path: Path, kind: type[R]) -> R:
    """The record of `kind` at `path`; ValueError for another kind, a missing or an extra
    field."""
    payload = read_json(path)
    if payload.pop("kind", None) != kind.KIND:
        raise ValueError(f"{path} is not a {kind.KIND} record")
    expected = {field.name for field in dataclasses.fields(kind)}
    if set(payload) != expected:
        raise ValueError(
            f"{path}: the fields differ from those of {kind.KIND}: missing "
            f"{sorted(expected - set(payload))}, extra {sorted(set(payload) - expected)}"
        )
    return kind(**payload)


def runtime_identity(runtime: dict | None) -> dict:
    """The platform a runtime field (`text8_setup.runtime`) records
    (`runtime.device.platform_identity`): the torch version, the device type, the GPU's
    identity and the device's settings; nulls where it records none."""
    if not isinstance(runtime, dict) or "device_settings" not in runtime:
        return {"torch": None, "device_type": None, "gpu": None, "settings": None}
    return platform_identity(runtime["device_settings"], runtime.get("torch"))


def record_identity(record: ResultRecord) -> dict:
    """The platform a record was made on: `runtime_identity` of its runtime field."""
    return runtime_identity(getattr(record, "runtime", None))


def reusable[R: ResultRecord](
    path: Path,
    stamp: Stamp,
    identity: dict,
    candidate: dict | None,
    kind: type[R] | None = None,
) -> R | None:
    """The one reuse check of every v1.1 stage (owner, 2026-12-03: no record is reused or
    resumed on any mismatch). None when `path` does not exist, or holds a record of other code
    or protocol values (`check_other_code`, before any work, refuses those unless
    --replace-other-code, and the stage then makes it again). The record when its code
    fingerprint, protocol values, data checksum, torch version, device type, GPU identity and
    device settings (`identity`, `runtime.device.platform_identity`) and, unless `candidate` is
    None, the candidate it was trained with all match. ValueError, naming each differing field
    with its recorded and its current value, otherwise: such a record is never reused and never
    replaced silently ("Completely reproducible results are not guaranteed across PyTorch releases,
    individual commits, or different platforms", PyTorch 2.15 Reproducibility notes)."""
    if not path.exists():
        return None
    record = read_any(path) if kind is None else read_record(path, kind)
    if record.code_fingerprint != stamp.code_fingerprint or differing(
        record.protocol, stamp.protocol
    ):
        return None
    require_same_run(path, record, stamp.data_sha256, identity, candidate)
    return record


def require_same_run(
    path: Path, record: ResultRecord, data_sha256: str, identity: dict, candidate: dict | None
) -> None:
    """ValueError, naming each differing field with its recorded and its current value, unless
    `record` was made from the data `data_sha256`, on the platform `identity` and, unless
    `candidate` is None, with `candidate` (`reusable`)."""
    found = {"data_sha256": record.data_sha256, **record_identity(record),
             "candidate": getattr(record, "candidate", None)}  # fmt: skip
    current = {"data_sha256": data_sha256, **identity, "candidate": candidate}
    names = [
        *(["data_sha256"] if found["data_sha256"] != data_sha256 else []),
        *platform_differences(found, identity),
        *(["candidate"] if candidate is not None and found["candidate"] != candidate else []),
    ]
    if names:
        listed = "; ".join(f"{n}: recorded {found[n]}, current {current[n]}" for n in names)
        raise ValueError(
            f"{path} was made from other data, on another platform or with another candidate "
            f"({listed}); it is "
            "not reused: move it aside, then run the same command to make it again"
        )  # fmt: skip


def checked_record(path: Path, stamp: Stamp, then: str) -> ResultRecord | None:
    """The record at `path`, of another stage, for a stage that reads it: None if it is missing
    or was written by other code; ValueError, naming each differing field with its recorded and
    its current value, if it was written with other protocol values than `stamp`'s (`then` says
    what to do)."""
    if not path.exists():
        return None
    record = read_any(path)
    if record.code_fingerprint != stamp.code_fingerprint:
        return None
    require_values(path, record.protocol, stamp.protocol, then)
    return record


def require_values(path: Path, recorded: dict | None, current: dict, then: str) -> None:
    """ValueError naming each field whose value in `recorded` (the protocol values a record of
    `path` carries) differs from `current`."""
    names = differing(recorded, current)
    if names:
        raise ValueError(
            f"{path} was written with other protocol values: {describe(names, recorded, current)}"
            f"; {then}"
        )


def check_other_code(directory: Path, provenance: Provenance, protocol: dict) -> None:
    """Before any work: StaleResultsError listing every record under `directory` written by
    other code (`runner.refuse_replacing`), then every one written with other protocol values
    than `protocol`, with the fields that differ, unless `provenance.replace_other_code`."""
    paths = sorted(directory.rglob("*.json")) if directory.exists() else []
    payloads = {path: read_json(path) for path in paths}
    refuse_replacing(
        [p for p, payload in payloads.items()
         if payload.get("code_fingerprint") != provenance.fingerprint],
        provenance,
    )  # fmt: skip
    values = {
        path: names
        for path, payload in payloads.items()
        if (names := differing(payload.get("protocol"), protocol))
    }
    if values and not provenance.replace_other_code:
        listing = "\n".join(f"  {path} ({', '.join(names)})" for path, names in values.items())
        raise StaleResultsError(
            f"{len(values)} records were written with other protocol values and would be "
            f"replaced (the fields that differ in parentheses):\n{listing}\nThey are never "
            "replaced without --replace-other-code; move them away, or pass "
            "--replace-other-code to replace them."
        )


def read_any(path: Path) -> ResultRecord:
    """The record at `path`, of the kind its file names, among the registered kinds
    (`register`)."""
    kind = read_json(path).get("kind")
    if kind not in RECORDS:
        raise ValueError(f"{path} holds no registered v1.1 record (kind {kind!r})")
    return read_record(path, RECORDS[kind])


def listed_records(directory: Path) -> list[tuple[Path, ResultRecord]]:
    """Every record under `directory` with its path, diverged runs included, in path order:
    what a report reads, so that no run is left out silently."""
    return [(path, read_any(path)) for path in sorted(directory.rglob("*.json"))]


def list_records(directory: Path) -> list[ResultRecord]:
    """Every record under `directory`, diverged runs included, in path order."""
    return [record for _, record in listed_records(directory)]


def check_stamps(groups: Mapping[str, Sequence[tuple[Path, ResultRecord]]]) -> None:
    """Before a report uses them: the records of each experiment module (the keys of `groups`,
    for example "text8_lm" and "text8_eval") carry one code fingerprint, and every protocol
    field that occurs in more than one record has one value in all of them. ValueError naming the
    files of each fingerprint, or of each value of a field, otherwise."""
    for experiment, records in groups.items():
        by_fingerprint: dict[str, list[str]] = {}
        for path, record in records:
            by_fingerprint.setdefault(record.code_fingerprint, []).append(str(path))
        if len(by_fingerprint) > 1:
            listed = "; ".join(f"{fp}: {paths}" for fp, paths in sorted(by_fingerprint.items()))
            raise ValueError(f"the {experiment} records carry more than one code fingerprint: "
                             f"{listed}")  # fmt: skip
    values: dict[str, dict[str, list[str]]] = {}
    for records in groups.values():
        for path, record in records:
            for name, value in record.protocol.items():
                key = json.dumps(value, sort_keys=True)
                values.setdefault(name, {}).setdefault(key, []).append(str(path))
    mixed = {name: found for name, found in values.items() if len(found) > 1}
    if mixed:
        listed = "; ".join(
            f"{name}: " + ", ".join(f"{value} in {paths}" for value, paths in found.items())
            for name, found in sorted(mixed.items())
        )
        raise ValueError(f"the records carry more than one value of a protocol field: {listed}")
