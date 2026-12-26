"""The result records of the v1.1 evaluation stages of `text8_eval` (method.md section 23.7), in
the form of `records_v11`: one record type per result kind, each ending with its `Stamp`.

They are apart from the training records so that the fingerprint of `text8_lm`, which imports
`records_v11` only, does not cover them: a change of an evaluation record changes the fingerprints
of the evaluation (and of the report) only. Importing this module registers its kinds
(`records_v11.register`), so that `read_any` reads them.
"""

from dataclasses import dataclass
from typing import ClassVar

from equipoise.experiments.records_v11 import ResultRecord, register


@dataclass(frozen=True)
class EvaluationExcluded(ResultRecord):
    """A checkpoint an evaluation stage cannot evaluate because its `final` run diverged before
    the mark (method.md section 23.7): written where the checkpoint's records would be, so that
    a report counts it."""

    KIND: ClassVar[str] = "evaluation_excluded"

    stage: str
    family: str
    seed: int
    mark: int
    reason: str
    """The divergence's reason, from the `DivergedRun`."""
    diverged_run: str
    """The path of the `DivergedRun`, relative to the results."""
    training_fingerprint: str
    """The code fingerprint of the training (`text8_lm`) that wrote the checkpoint evaluated (its
    `final` record's), checked by the report against the current training code."""
    candidate: dict
    """The tuned candidate the checkpoint was trained with (its `final` record's): a record is
    reused only for the same candidate (`records_v11.reusable`)."""
    runtime: dict
    """The environment and the device it was evaluated on (`text8_setup.runtime`; on CUDA the
    device's settings and the GPU), wall-clock seconds null."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class EntropyTargetRecord(ResultRecord):
    """The entropy target of C2, computed once from the validation split and cached (design.md
    section 4.9, item 11)."""

    KIND: ClassVar[str] = "entropy_target"

    sample_length: int
    mean: float
    lower_quartile: float
    upper_quartile: float
    slices: int
    runtime: dict
    """The environment and the device it was computed on (`text8_setup.runtime`)."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class GenerationPoint(ResultRecord):
    """C2 and W3: one knob value of one cooled-down checkpoint at the entropy target."""

    KIND: ClassVar[str] = "generation_point"

    family: str
    seed: int
    mark: int
    knob: int
    search_outcome: str
    temperature: float | None
    """The temperature whose entropy matches the target; null unless found."""
    entropy: float | None
    evaluations: list
    """Every [temperature, entropy] the search evaluated."""
    ngram_divergence: float | None
    ncd: float | None
    curve: list
    """At every temperature of the grid: its entropy, n-gram divergence and NCD."""
    generation_flops_per_character: float
    own_score_flops_per_character: float
    uncached_flops_per_character: float
    samples_file: str
    samples_sha256: str
    training_fingerprint: str
    """The code fingerprint of the training (`text8_lm`) that wrote the checkpoint evaluated (its
    `final` record's), checked by the report against the current training code."""
    candidate: dict
    """The tuned candidate the checkpoint was trained with (its `final` record's): a record is
    reused only for the same candidate (`records_v11.reusable`)."""
    runtime: dict
    """The environment and the device it was evaluated on (`text8_setup.runtime`; on CUDA the
    device's settings and the GPU), wall-clock seconds null."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class SelectionResult(ResultRecord):
    """C3 and W4: candidates chosen by the family's own score only, judged afterwards."""

    KIND: ClassVar[str] = "selection"

    family: str
    seed: int
    mark: int
    prompts: int
    candidates: int
    chosen: list
    """The index of the chosen candidate of each prompt, by the own score alone."""
    chosen_error: float
    random_error: float
    oracle_error: float
    fraction: float | None
    own_score_seconds: dict
    """The timing of the own score (`metrics.latency.time_own_score`), a cost of C3."""
    training_fingerprint: str
    """The code fingerprint of the training (`text8_lm`) that wrote the checkpoint evaluated (its
    `final` record's), checked by the report against the current training code."""
    candidate: dict
    """The tuned candidate the checkpoint was trained with (its `final` record's): a record is
    reused only for the same candidate (`records_v11.reusable`)."""
    runtime: dict
    """The environment and the device it was evaluated on (`text8_setup.runtime`; on CUDA the
    device's settings and the GPU), wall-clock seconds null."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class OodResult(ResultRecord):
    """C4: the BPC on the test split and on the out-of-distribution text, and their ratio."""

    KIND: ClassVar[str] = "ood"

    family: str
    seed: int
    mark: int
    test_bpc: float
    ood_bpc: float
    ratio: float
    bpc_label: str
    training_fingerprint: str
    """The code fingerprint of the training (`text8_lm`) that wrote the checkpoint evaluated (its
    `final` record's), checked by the report against the current training code."""
    candidate: dict
    """The tuned candidate the checkpoint was trained with (its `final` record's): a record is
    reused only for the same candidate (`records_v11.reusable`)."""
    runtime: dict
    """The environment and the device it was evaluated on (`text8_setup.runtime`; on CUDA the
    device's settings and the GPU), wall-clock seconds null."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class LatencyResult(ResultRecord):
    """C6: the time of `Sampler.generate` alone at one point and batch size, with its
    conditions; point 2 is null where the quality level is not reached."""

    KIND: ClassVar[str] = "latency"

    family: str
    seed: int
    mark: int
    point: int
    knob: int | None
    batch_size: int
    time_to_first_character: dict | None
    throughput: dict | None
    training_fingerprint: str
    """The code fingerprint of the training (`text8_lm`) that wrote the checkpoint evaluated (its
    `final` record's), checked by the report against the current training code."""
    candidate: dict
    """The tuned candidate the checkpoint was trained with (its `final` record's): a record is
    reused only for the same candidate (`records_v11.reusable`)."""
    runtime: dict
    """The environment and the device it was evaluated on (`text8_setup.runtime`; on CUDA the
    device's settings and the GPU), wall-clock seconds null."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class StepCountResult(ResultRecord):
    """Item 25: the EBT's BPC at a small step count, in distribution or at a distance point."""

    KIND: ClassVar[str] = "step_count"

    seed: int
    mark: int
    split: str
    steps: int
    bpc: float
    bpc_label: str
    training_fingerprint: str
    """The code fingerprint of the training (`text8_lm`) that wrote the checkpoint evaluated (its
    `final` record's), checked by the report against the current training code."""
    candidate: dict
    """The tuned candidate the checkpoint was trained with (its `final` record's): a record is
    reused only for the same candidate (`records_v11.reusable`)."""
    runtime: dict
    """The environment and the device it was evaluated on (`text8_setup.runtime`; on CUDA the
    device's settings and the GPU), wall-clock seconds null."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


@dataclass(frozen=True)
class SweepResult(ResultRecord):
    """Item 10's secondary sweep: the EBT's test BPC at a declared step count, with its FLOPs."""

    KIND: ClassVar[str] = "step_sweep"

    seed: int
    mark: int
    steps: int
    bpc: float
    bpc_label: str
    evaluation_flops: int
    training_fingerprint: str
    """The code fingerprint of the training (`text8_lm`) that wrote the checkpoint evaluated (its
    `final` record's), checked by the report against the current training code."""
    candidate: dict
    """The tuned candidate the checkpoint was trained with (its `final` record's): a record is
    reused only for the same candidate (`records_v11.reusable`)."""
    runtime: dict
    """The environment and the device it was evaluated on (`text8_setup.runtime`; on CUDA the
    device's settings and the GPU), wall-clock seconds null."""
    code_fingerprint: str
    data_sha256: str
    protocol: dict
    protocol_sha256: dict


register(
    EvaluationExcluded, EntropyTargetRecord, GenerationPoint, SelectionResult, OodResult,
    LatencyResult, StepCountResult, SweepResult,
)  # fmt: skip
