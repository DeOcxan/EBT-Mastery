"""The checks of the v1.1 records before a report or a figure uses them (method.md section
24.6), beside the shared stamp check `records_v11.check_stamps` (one code fingerprint per
experiment module, one value per protocol field).

`check_sources` refuses, naming the files of each value:

- a record not written by the current code of its experiment module (`code_fingerprint` of
  `text8_lm`, `text8_eval`, `text8_pilot`): a self-consistent set of records of older code is not
  reported (owner, 2026-12-03); an evaluation record whose checkpoints were not trained by the
  current training code (its `training_fingerprint`), and a pilot report of other training code
  than the `text8_lm` records';

- records with more than one data SHA-256, across every experiment module (training, pilot and
  evaluation together), such as a mix of records on the synthetic stand-in text and on text8;
- records made on more than one platform (`check_one_platform`): "Completely reproducible
  results are not guaranteed across PyTorch releases, individual commits, or different
  platforms" (PyTorch 2.15 Reproducibility notes), so one report rests on one platform;
- records with more than one SHA-256 of one configuration's protocol data file ("training",
  "evaluation");
- a record whose protocol values differ from those of the tier's configurations, field by
  field: the report enumerates its comparisons from these configurations, so the records must be
  of them.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from equipoise.experiments.evaluation_config import EvaluationConfig
from equipoise.experiments.protocol_config import ProtocolConfig
from equipoise.experiments.protocol_files import as_data, describe, differing
from equipoise.experiments.records_pilot import PilotReport
from equipoise.experiments.records_v11 import ResultRecord, check_stamps, record_identity
from equipoise.fingerprint import code_fingerprint
from equipoise.runtime.device import platform_differences

TRAINING = "text8_lm"
"""The experiment module of the training records, whose code every evaluation record's
checkpoints and the pilot's choices must come from."""


def by_value(items) -> dict[str, list[str]]:
    """The paths of each value, for (value, path) pairs."""
    found: dict[str, list[str]] = {}
    for value, path in items:
        found.setdefault(str(value), []).append(str(path))
    return found


def listed(found: dict[str, list[str]]) -> str:
    return "; ".join(f"{value}: {paths}" for value, paths in sorted(found.items()))


def tier_values(protocol: ProtocolConfig, evaluation: EvaluationConfig) -> dict:
    """Every value of both configurations of a tier, in the form the records carry them."""
    return {**as_data(protocol), **as_data(evaluation)}


def check_current_code(groups: Mapping[str, Sequence[tuple[Path, ResultRecord]]]) -> None:
    """ValueError naming each record not written by the current code of its experiment module
    (the keys of `groups`), and each evaluation record or pilot report whose training
    fingerprint (`training_fingerprint`) is not the current training code's (`text8_lm`)."""
    current = {module: code_fingerprint(module) for module in groups}
    training = code_fingerprint(TRAINING)
    for module, records in groups.items():
        for path, record in records:
            if record.code_fingerprint != current[module]:
                raise ValueError(
                    f"{path} was written by other code than the current {module} "
                    f"({record.code_fingerprint}, current {current[module]}); run its stage again"
                )
            linked = getattr(record, "training_fingerprint", None)
            if linked is not None and linked != training:
                raise ValueError(
                    f"{path} rests on training of other code than the current {TRAINING} "
                    f"({linked}, current {training}); run its stage again"
                )


def check_one_platform(every: Sequence[tuple[Path, ResultRecord]]) -> None:
    """ValueError naming the first record whose platform (`records_v11.record_identity`: torch,
    device type, GPU and settings) differs from the first record's, by
    `runtime.device.platform_differences` (a null GPU field is a mismatch); records without a
    runtime field (the parameter check) are not compared."""
    made = [(path, record_identity(record)) for path, record in every
            if getattr(record, "runtime", None) is not None]  # fmt: skip
    if not made:
        return
    first_path, first = made[0]
    for path, identity in made:
        differing = platform_differences(first, identity)
        if differing:
            listed_fields = "; ".join(
                f"{n}: {first.get(n)} in {first_path}, {identity.get(n)} in {path}"
                for n in differing
            )
            raise ValueError(f"the records were made on more than one platform ({listed_fields})")


def check_final_candidates(
    final: Sequence[tuple[Path, ResultRecord]], pilot_path: Path, pilot: PilotReport
) -> None:
    """ValueError naming each `final` record (a mark or a divergence) whose candidate is not the
    candidate the pilot ran on for its family (`PilotReport.candidates`): the report's
    checkpoints and the pilot that fixed the list rest on the same tuned choices (design.md
    section 4.9, item 28)."""
    for path, record in final:
        candidate = getattr(record, "candidate", None)
        if candidate is None:
            continue
        ran = pilot.candidates.get(record.family)
        if candidate != ran:
            raise ValueError(
                f"{path} was trained with another {record.family} candidate ({candidate}) than "
                f"the pilot ran on ({ran}, {pilot_path}); run final again on the tuned choice"
            )


def check_sources(
    groups: Mapping[str, Sequence[tuple[Path, ResultRecord]]],
    protocol: ProtocolConfig,
    evaluation: EvaluationConfig,
) -> None:
    """`check_stamps` on `groups` (by experiment module), then the checks of this module's
    docstring against the tier's `protocol` and `evaluation`. ValueError naming the files."""
    check_stamps(groups)
    check_current_code(groups)
    every = [item for records in groups.values() for item in records]
    check_one_platform(every)
    found = by_value((record.data_sha256, path) for path, record in every)
    if len(found) > 1:
        raise ValueError(f"the records carry more than one data SHA-256: {listed(found)}")
    for name in sorted({key for _, record in every for key in record.protocol_sha256}):
        found = by_value(
            (record.protocol_sha256[name], path)
            for path, record in every
            if name in record.protocol_sha256
        )
        if len(found) > 1:
            raise ValueError(f"the records carry more than one SHA-256 of the {name} protocol "
                             f"file: {listed(found)}")  # fmt: skip
    current = tier_values(protocol, evaluation)
    for path, record in every:
        names = differing(record.protocol, {n: current[n] for n in record.protocol if n in current})
        if names:
            raise ValueError(
                f"{path} was written with other protocol values than the {protocol.tier} "
                f"tier's: {describe(names, record.protocol, current)}"
            )
