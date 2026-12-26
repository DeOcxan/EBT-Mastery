"""The evaluation configuration of the v1.1 text8 runs: every value of the evaluation stages of
`text8_eval` (`c2`, `c3`, `c4`, `c6`, `t25`, `step-sweep`) and of the pilot's seeds and metrics
(`text8_pilot`), apart from the training configuration (`experiments/protocol_config.py`).

Only `text8_eval` and `text8_pilot` import this module. The full tier's values are the protocol
data file `src/equipoise/protocol/text8_evaluation.toml` (`experiments/protocol_files.py`), so
the code fingerprint covers no value; each evaluation record carries the values of this
configuration it depends on (`values(stage)`), with those of the checkpoints it reads, and is
stale when one of them changes (method.md section 23.7). A value that design.md section 4.9
leaves open is `Open(item)`, as in the training configuration; `FULL_EVALUATION` holds every open
one as `Open`, `FAST_EVALUATION` test values only, in code.
"""

from dataclasses import dataclass

from equipoise.experiments.protocol_files import (
    PROTOCOL_DIRECTORY,
    Open,
    open_fields,
    read_config,
    values_of,
)


@dataclass(frozen=True)
class EvaluationConfig:
    tier: str
    """"full" or "fast", that of the training configuration it goes with."""
    pilot_seeds: int | Open
    """Seeds per family of the pilot; its run set is every family with these seeds (item 28)."""
    pilot_metrics: tuple | Open
    """The metrics the pilot reports (items 1 and 9): names of `pilot.METRICS`."""
    late_curve_windows: tuple | Open
    """The windows of the late-curve noise, as fractions of a run's FLOPs (item 18)."""
    ngram_order: int | Open
    """n of the character n-gram divergence (item 8)."""
    temperature_grid: tuple | Open
    """The temperatures of the quality-entropy curve, increasing (item 11); the temperature
    search bisects between the two neighbouring grid points whose entropies bracket the
    target."""
    temperature_tolerance: float | Open
    """How close to the target an entropy must come for the search to stop (item 11)."""
    temperature_iterations: int | Open
    """The most bisection steps of the temperature search (item 11)."""
    sample_length: int | Open
    """Characters per sample (items 11 and 12)."""
    sample_count: int | Open
    """Samples per model and point (item 12)."""
    prompt: str | Open
    """The prompt of every sample (item 12)."""
    pilot_knob: int | Open
    """The knob value of the pilot's samples (items 11 and 12)."""
    ncd_pairing: str | Open
    """How samples and held-out text become x and y of the NCD: a name of
    `sample_quality.PAIRINGS` (item 8)."""
    compressor: tuple | Open
    """The NCD's compressor: ("gzip", level), ("bzip2", level) or ("xz", level, dictionary)
    (item 8)."""
    reference_split: str | Open
    """The held-out split C2 compares samples with: "validation" or "test" (item 8)."""
    evaluation_marks: dict | Open
    """Per evaluation stage, the indices of the compute marks it evaluates (items 5 and 12)."""
    c2_knobs: tuple
    """The knob grid of C2: 1, 2, 4, …, 64 (questions.md C2)."""
    c3_prompts: tuple | Open
    """The prompts of C3 (item 12)."""
    c3_candidates: int | Open
    """Candidates per prompt, N (item 12)."""
    c3_temperature: float | Open
    """The sampling temperature of the C3 candidates (item 11)."""
    c3_knob: int | Open
    """The knob of the C3 candidates' generation and of the timing of their own score
    (item 12)."""
    c3_judge: str | Open
    """How better candidates are judged: a name of `selection_v11.JUDGES` (item 8)."""
    judge_ngram_order: int | Open
    """The order of the n-gram model of the judge (item 8)."""
    own_score_repeats: int | Open
    """Timed calls of the own score, a cost of C3 (item 16)."""
    own_score_warmup_calls: int | Open
    """Untimed calls of the own score before its timed calls (item 16)."""
    quality_level: dict | Open
    """C6's common quality level: {"metric": a C2 sample metric, "value": its level}
    (item 16)."""
    c6_batch_sizes: tuple | Open
    """The batch sizes of C6 (item 16)."""
    c6_warmup_calls: int | Open
    """Untimed calls before C6's timed calls (item 16)."""
    c6_characters: int | Open
    """Characters per row of C6's throughput (item 16)."""
    c6_temperature: float | Open
    """The sampling temperature of C6's timed generation, recorded in the conditions of every
    timing (item 16)."""
    c6_timed_calls: int
    """Timed calls per point: 23 886, the 90th percentile within 0.5% at 99% confidence
    (design.md section 4.5, 2026-11-26; `metrics.latency.repeats_for_percentile`)."""
    distance_points: tuple | Open
    """Item 25's out-of-distribution points: names of `evaluation_v11.DISTANCE_POINTS`
    (item 25)."""
    step_sweep_counts: tuple | Open
    """Item 10's secondary step counts: [1, 2, 3, 4, 8, 16] in the full tier (owner, 2026-12-03;
    design.md section 4.9, item 10)."""

    def unset(self, stage: str) -> list[str]:
        """Every field `stage` needs of this configuration that is still open, with its item."""
        return open_fields(self, EVALUATION_FIELDS[stage])

    def source_sha256(self) -> str | None:
        """The SHA-256 of this tier's evaluation data file (`EVALUATION_SHA256`)."""
        return EVALUATION_SHA256[self.tier]

    def values(self, stage: str) -> dict:
        """The values of this configuration the records of `stage` depend on and carry
        (`RECORDED_EVALUATION`), in the form of the protocol files."""
        return values_of(self, RECORDED_EVALUATION[stage])


SAMPLE_FIELDS = (
    "ngram_order", "temperature_grid", "temperature_tolerance",
    "temperature_iterations", "sample_length", "sample_count", "prompt",
)  # fmt: skip
NCD_FIELDS = ("ncd_pairing", "compressor")
GENERATION_FIELDS = ("evaluation_marks", *SAMPLE_FIELDS, "reference_split", *NCD_FIELDS)
EVALUATION_FIELDS = {
    "pilot": ("pilot_seeds", "pilot_metrics", "late_curve_windows", "pilot_knob",
              *SAMPLE_FIELDS, *NCD_FIELDS),
    "c2": GENERATION_FIELDS,
    "c3": ("evaluation_marks", "c3_prompts", "c3_candidates", "c3_temperature", "c3_knob",
           "c3_judge", "judge_ngram_order", "sample_length",
           "own_score_repeats", "own_score_warmup_calls"),
    "c4": ("evaluation_marks",),
    "c6": (*GENERATION_FIELDS, "quality_level", "c6_batch_sizes", "c6_warmup_calls",
           "c6_characters", "c6_temperature"),
    "t25": ("evaluation_marks", "distance_points"),
    "step-sweep": ("evaluation_marks", "step_sweep_counts"),
}  # fmt: skip
"""The evaluation fields each stage that reads this configuration needs (the pilot's and the
evaluation stages'; a training stage reads none)."""
RECORDED_EVALUATION = {
    **{
        stage: tuple(name for name in fields if name != "evaluation_marks")
        for stage, fields in EVALUATION_FIELDS.items()
    },
    "c6": (*(n for n in EVALUATION_FIELDS["c6"] if n != "evaluation_marks"), "c2_knobs",
           "c6_timed_calls"),
}  # fmt: skip
"""The evaluation values each stage's records depend on: the fields it needs, without
`evaluation_marks`, which only selects the checkpoints (each record is of one checkpoint); C6
also depends on C2's knob grid, from which point 2 takes its knob, and on its count of timed
calls."""

EVALUATION_FILE = PROTOCOL_DIRECTORY / "text8_evaluation.toml"
CONVERTERS = {
    name: tuple
    for name in (
        "pilot_metrics", "late_curve_windows", "temperature_grid", "compressor", "c2_knobs",
        "c3_prompts", "c6_batch_sizes", "distance_points", "step_sweep_counts",
    )
} | {
    "evaluation_marks": lambda table: {stage: tuple(marks) for stage, marks in table.items()},
}  # fmt: skip
"""How each field that is not a plain number, string or mapping is read from the file."""
FULL_EVALUATION, FULL_EVALUATION_SHA256 = read_config(EvaluationConfig, EVALUATION_FILE, CONVERTERS)
"""The full tier, read from `src/equipoise/protocol/text8_evaluation.toml`, and the file's
SHA-256."""

FAST_EVALUATION = EvaluationConfig(
    tier="fast",
    pilot_seeds=2,
    pilot_metrics=("validation_bpc", "ngram_divergence", "ncd"),
    late_curve_windows=(0.5,),
    ngram_order=2,
    temperature_grid=(0.5, 1.0, 2.0),
    temperature_tolerance=0.2,
    temperature_iterations=6,
    sample_length=12,
    sample_count=4,
    prompt=" the",
    pilot_knob=1,
    ncd_pairing="joined",
    compressor=("gzip", 9),
    reference_split="validation",
    evaluation_marks={stage: (1,) for stage in ("c2", "c3", "c4", "c6", "t25", "step-sweep")},
    c2_knobs=(1, 2),
    c3_prompts=(" the", " of"),
    c3_candidates=3,
    c3_temperature=1.0,
    c3_knob=1,
    c3_judge="ngram_bpc",
    judge_ngram_order=2,
    own_score_repeats=2,
    own_score_warmup_calls=0,
    quality_level={"metric": "ngram_divergence", "value": 1.0},
    c6_batch_sizes=(1,),
    c6_warmup_calls=0,
    c6_characters=4,
    c6_temperature=1.0,
    c6_timed_calls=3,
    distance_points=("ood",),
    step_sweep_counts=(1, 2),
)
"""Test values only. The judge's n-gram order is 2: on the fast training text every order above
1 has a positive discount, so no candidate's bits per character are infinite (`selection_v11`
refuses a judge where a discount is 0)."""

EVALUATION_TIERS = {"full": FULL_EVALUATION, "fast": FAST_EVALUATION}
EVALUATION_SHA256 = {"full": FULL_EVALUATION_SHA256, "fast": None}
"""The SHA-256 of each tier's evaluation data file; None for the fast tier's test values."""
