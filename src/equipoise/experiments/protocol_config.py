"""The training configuration of the v1.1 text8 runs: every value a training stage of `text8_lm`
needs (`tune`, `final`, `warmup-robustness`, `c5`, `c7`, `w5`), and the training values the pilot
and the evaluation stages share with them.

The values of the evaluation stages and of the pilot's metrics are a separate configuration,
`experiments/evaluation_config.py`, which `text8_lm` never imports.

The full tier's values are data: the protocol data file `src/equipoise/protocol/
text8_training.toml`, read here (`experiments/protocol_files.py`), so the code fingerprint, which
hashes Python source only, covers code and no value. What makes a record stale is a change of a
value it depends on: `values(stage)` gives the values a stage's records depend on and carry, and
a stage that reads another stage's records checks the values they carry against the current
ones, field by field (method.md section 23.7). A value tuning did not use (the seeds of the
later stages, the C5, C7 and W5 fields) is no value of a tuned choice, so filling it leaves every
choice current.

A value that design.md section 4.9 leaves open is `Open(item)`. `unset(stage)` names, before any
work, every field a stage needs that is still open, with its item; `text8_common.checked_seeds`
refuses the stage with the names of both configurations. The full tier (`FULL`) holds the
decided values with their source and every open one as `Open`; the fast tier (`FAST`) holds test
values for every field, in code, for the tests and smoke runs on the first 100 000 characters of
text8 (`tasks/text8.py: FAST_SPLIT`) only.
"""

from dataclasses import dataclass

from equipoise.config import (
    TEXT_LANGEVIN_STD,
    TEXT_STEP_SIZE_JITTER,
    TEXT_STEPS_MAX,
    TEXT_STEPS_MIN,
    Family,
    TextTransformerConfig,
    ThinkingConfig,
    TrainingMode,
)
from equipoise.experiments.protocol_files import (
    PROTOCOL_DIRECTORY,
    Open,
    open_fields,
    read_config,
    values_of,
)
from equipoise.tasks.text8 import SYMBOLS

__all__ = ["FAST", "FULL", "TIERS", "Open", "ProtocolConfig", "open_fields"]


@dataclass(frozen=True)
class ProtocolConfig:
    tier: str
    """"full" or "fast"; a configuration runs only at its own tier."""
    context_length: int
    """Characters per window: 256 at the full tier (item 3, owner 2026-11-24)."""
    model: TextTransformerConfig | Open
    """The single model size of v1.1 (item 2)."""
    effective_batch: int | Open
    """Fresh windows per optimizer step, the same for both families (item 6)."""
    micro_batches: dict | Open
    """Micro-batches per optimizer step of each family, to fit memory (from M1, with item 6)."""
    evaluation_batch: int | Open
    """Rows per chunk of every BPC evaluation, to fit memory (from M1, with item 6)."""
    marks: tuple | Open
    """The compute marks in training FLOPs (item 5)."""
    cooldown_fraction: float | Open
    """0.2, or 0.1 as the cheaper alternative (item 5)."""
    warmup_steps: int | Open
    """The common W (item 7, fixed with item 5 under the rule of `training/warmup.py`)."""
    beta2: float
    """AdamW's β2: 0.999 (Table D.2, method.md 18.4); the floor of W is 2 / (1 - β2)."""
    weight_decay: float
    """0.01 (method.md 22.1)."""
    gradient_clip: float
    """1.0 (method.md 22.1)."""
    thinking: ThinkingConfig
    """The EBT's S2 thinking of method.md 22.1; α comes from tuning."""
    checkpoint_seconds: float
    """The interval of the resumable state: 1 800 s (owner, 2026-11-27)."""
    validate_every: int | Open
    """Trunk optimizer steps between validations (item 5; their cost from M1b)."""
    validation_characters: int | Open
    """Characters of the validation split read by each validation during training (item 5)."""
    trial_axes: dict | Open
    """Per family, its declared trial space: {axis: values} in the declared axis order (item 7)."""
    trial_total: int | Open
    """Trials per family, the edge-rule reserve included (item 7)."""
    trial_reserve: int | Open
    """The edge-rule reserve inside the total (item 7)."""
    seeds_per_trial: int | Open
    """Seeds per trial (item 7)."""
    scoring_mark: int | Open
    """The compute mark, in training FLOPs, at which trials are scored (item 7)."""
    tuning_characters: int | Open
    """The data size of the trials: a prefix of the training split (item 7)."""
    confirmatory_seeds: int | Open
    """Seeds per family of the final runs, and so of the checkpoints every evaluation stage
    reads (item 1: the power rule after the pilot, within the machine-time cap)."""
    robustness_seeds: int | Open
    """Seeds per family and warm-up of the warm-up robustness runs (item 7)."""
    c5_subsets: dict | Open
    """C5: per prefix size in characters, its marks in training FLOPs (items 5 and 31); the size
    of the whole training split is read from `final`."""
    c7_seeds: int | Open
    """Seeds per C7 point, the first of `final`'s (item 17)."""
    c7_divergence_rule: str | Open
    """What counts as a diverged C7 run: a name of `training_stages.DIVERGENCE_RULES` (item 17)."""
    c7_mark: int | Open
    """C7's compute mark in training FLOPs (item 22)."""
    c7_characters: int | Open
    """C7's data size, a prefix of the training split (item 22)."""
    w5_components: dict | Open
    """Per family, the training components W5 ablates: names of `ablations.COMPONENTS` (item 21)."""
    w5_runs: int | Open
    """Runs per component (item 21)."""
    w5_mark: int | Open
    """W5's compute mark in training FLOPs (item 21)."""
    w5_characters: int | Open
    """W5's data size, a prefix of the training split (item 21)."""

    def unset(self, stage: str) -> list[str]:
        """Every field `stage` needs of this configuration that is still open, with its item."""
        return open_fields(self, STAGE_FIELDS[stage])

    def values(self, stage: str) -> dict:
        """The values the records of `stage` depend on and carry (`RECORDED_FIELDS`), in the
        form of the protocol files (`protocol_files.as_data`)."""
        return values_of(self, RECORDED_FIELDS[stage])

    def run_values(self) -> dict:
        """The values every engine run reads (`RUN_FIELDS`), written into its run record."""
        return values_of(self, RUN_FIELDS)

    def source_sha256(self) -> str | None:
        """The SHA-256 of this tier's protocol data file (`PROTOCOL_SHA256`), for traceability."""
        return PROTOCOL_SHA256[self.tier]

    def warmup_marks(self) -> tuple:
        """The marks the common W is decided over: the marks of item 5 and the scoring mark of
        tuning, all fixed with W before tuning (design.md section 4.9, item 7; owner,
        2026-11-28). A mark fixed later (C5's, C7's, W5's) never moves W: it must be one W
        admits (`training_stages.check_later_marks`)."""
        return (*self.marks, self.scoring_mark)


TRAINING_FIELDS = (
    "model", "effective_batch", "micro_batches", "evaluation_batch", "marks",
    "cooldown_fraction", "warmup_steps", "validate_every", "validation_characters",
)  # fmt: skip
TUNING_FIELDS = (
    "trial_axes", "trial_total", "trial_reserve", "seeds_per_trial", "scoring_mark",
    "tuning_characters",
)  # fmt: skip
TUNED = TRAINING_FIELDS + TUNING_FIELDS
C5_FIELDS = ("c5_subsets",)
C7_FIELDS = ("c7_divergence_rule", "c7_mark", "c7_characters")
W5_FIELDS = ("w5_components", "w5_mark", "w5_characters")
EVALUATION_STAGES = ("c2", "c3", "c4", "c6", "t25", "step-sweep")
STAGE_FIELDS = {
    "tune": TUNED,
    "final": (*TUNED, "confirmatory_seeds"),
    "warmup-robustness": (*TUNED, "robustness_seeds"),
    "pilot": TUNED,
    "c5": (*TUNED, "confirmatory_seeds", *C5_FIELDS),
    "c7": (*TUNED, "c7_seeds", *C7_FIELDS),
    "w5": (*TUNED, "w5_runs", *W5_FIELDS),
    **dict.fromkeys(EVALUATION_STAGES, (*TUNED, "confirmatory_seeds")),
}  # fmt: skip
"""The training fields each stage needs that may be open: every stage after `tune` reads the
tuned choices, and so needs the values tuning used; an evaluation stage needs those of the
checkpoints it reads and the count of their seeds."""

RUN_FIELDS = (
    "context_length", "model", "effective_batch", "micro_batches", "evaluation_batch", "marks",
    "cooldown_fraction", "warmup_steps", "beta2", "weight_decay", "gradient_clip", "thinking",
    "validate_every", "validation_characters",
)  # fmt: skip
"""Every value an engine run reads; `checkpoint_seconds` only sets when the resumable state is
written, and a resumed run equals an uninterrupted one bit for bit, so it is no value of a
result."""
TUNING_VALUES = (*RUN_FIELDS, *TUNING_FIELDS)
"""Every value tuning used: what its runs read, and its budget, trial axes, seeds per trial,
scoring mark and data size. A tuned choice carries these and no other; the stages after it
check them."""
RECORDED_FIELDS = {
    "tune": TUNING_VALUES,
    "final": TUNING_VALUES,
    "warmup-robustness": TUNING_VALUES,
    "pilot": TUNING_VALUES,
    "c5": (*TUNING_VALUES, *C5_FIELDS),
    "c7": (*TUNING_VALUES, *C7_FIELDS),
    "w5": (*TUNING_VALUES, *W5_FIELDS),
    **dict.fromkeys(EVALUATION_STAGES, TUNING_VALUES),
}  # fmt: skip
"""The training values the records of each stage depend on: those of the tuned choice it trains
with (the checkpoints of `final` it reads, for an evaluation stage), and the stage's own. A count
of seeds is no value of a record: each record is of one seed."""

S2_THINKING = ThinkingConfig(
    mode=TrainingMode.S2,
    step_size_jitter=TEXT_STEP_SIZE_JITTER,
    energy_scaled_step=True,
    steps_min=TEXT_STEPS_MIN,
    steps_max=TEXT_STEPS_MAX,
    langevin_std=TEXT_LANGEVIN_STD,
)
"""The S2 thinking of the text EBT (method.md 22.1, the values of v1.0); α is the step size of
the tuned trial."""

PROTOCOL_FILE = PROTOCOL_DIRECTORY / "text8_training.toml"
CONVERTERS = {
    "model": lambda table: TextTransformerConfig(**table),
    "micro_batches": lambda table: {Family(name): value for name, value in table.items()},
    "marks": tuple,
    "thinking": lambda table: ThinkingConfig(**{**table, "mode": TrainingMode(table["mode"])}),
    "trial_axes": lambda table: {
        Family(name): {axis: tuple(values) for axis, values in axes.items()}
        for name, axes in table.items()
    },
    "c5_subsets": lambda table: {int(size): tuple(marks) for size, marks in table.items()},
    "w5_components": lambda table: {Family(name): tuple(names) for name, names in table.items()},
}
"""How each field that is not a plain number or string is read from the protocol data file."""
FULL, FULL_SHA256 = read_config(ProtocolConfig, PROTOCOL_FILE, CONVERTERS)
"""The full tier, read from `src/equipoise/protocol/text8_training.toml`, and the file's
SHA-256, which every record of the full tier carries for traceability (`StageContext`)."""

FAST_MODEL = TextTransformerConfig(len(SYMBOLS), 8, 1, head_width=4)
FAST_STEP_FLOPS = 4_636_416
"""The largest optimizer step of the fast EBT (k = 4 on 4 fresh and 2 replayed rows of 16
characters), the unit of the fast marks."""

FAST = ProtocolConfig(
    tier="fast",
    context_length=16,
    model=FAST_MODEL,
    effective_batch=4,
    micro_batches={Family.AUTOREGRESSIVE: 2, Family.EBT: 2},
    evaluation_batch=64,
    marks=(12 * FAST_STEP_FLOPS, 16 * FAST_STEP_FLOPS),
    cooldown_fraction=0.25,
    warmup_steps=4,
    beta2=0.5,
    weight_decay=0.01,
    gradient_clip=1.0,
    thinking=S2_THINKING,
    checkpoint_seconds=1800.0,
    validate_every=2,
    validation_characters=800,
    trial_axes={
        Family.AUTOREGRESSIVE: {"learning_rate": (3e-3, 1e-2)},
        Family.EBT: {"learning_rate": (3e-3, 1e-2), "step_size": (0.5,)},
    },
    trial_total=3,
    trial_reserve=1,
    seeds_per_trial=1,
    scoring_mark=12 * FAST_STEP_FLOPS,
    tuning_characters=20_000,
    confirmatory_seeds=2,
    robustness_seeds=1,
    c5_subsets={
        20_000: (12 * FAST_STEP_FLOPS,),
        90_000: (12 * FAST_STEP_FLOPS, 16 * FAST_STEP_FLOPS),
    },
    c7_seeds=1,
    c7_divergence_rule="non_finite",
    c7_mark=12 * FAST_STEP_FLOPS,
    c7_characters=20_000,
    w5_components={Family.AUTOREGRESSIVE: ("no_weight_decay",), Family.EBT: ("no_langevin",)},
    w5_runs=1,
    w5_mark=12 * FAST_STEP_FLOPS,
    w5_characters=20_000,
)
"""Test values only. β2 = 0.5 gives a floor of 4 warm-up steps, above the fast ceiling of 2 (20%
of the EBT's 12 steps at the smallest mark), so the fast runs take the floor-over-ceiling path of
`training/warmup.py` on runs of a few steps."""

TIERS = {"full": FULL, "fast": FAST}
PROTOCOL_SHA256 = {"full": FULL_SHA256, "fast": None}
"""The SHA-256 of each tier's protocol data file; None for the fast tier, whose test values are
in code."""
