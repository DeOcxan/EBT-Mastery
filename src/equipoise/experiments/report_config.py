"""The rule configuration of the v1.1 text8 report (`tools/text8_report.py`; method.md section
24.6): per question, what the report's statistics are read against.

The full tier's values are the protocol data file `src/equipoise/protocol/text8_report.toml`,
read as the training and evaluation configurations are (`experiments/protocol_files.py`); its
fields were fixed on 29 November 2026 (owner; design.md section 4.9, items 1, 8, 9, 17, 19, 25
and 29 to 31), except those that depend on items still open, which name their item. The fast
tier (`FAST_REPORT`) holds test values, in code.

Each section of the report is one Holm family: a question's secondary family (C1's sample-quality
profile, C5's per-prefix differences, C6's 90th percentiles) and each family's own W3, W4 and W5
are sections of their own (`QUESTIONS`). Per section (`QuestionRules`):

- `comparisons`: the names of the comparisons that form its Holm family, and so its m, fixed in
  advance; a comparison whose data are undefined still counts in m; an empty list for a
  descriptive section, which tests nothing (item 10's sweep, the warm-up robustness, item 25's
  table);
- `primary_metric`: the metric, or the metrics, of its primary comparisons; `NO_PRIMARY` for a
  secondary or descriptive section;
- `minimum_effect`: per metric, where the noise term of its minimum effect comes from: the name
  of a pilot metric, whose blinded pooled standard deviation applies, or "floor only";
- `verdicts`: the verdict table, rows of {"when": {condition: value}, "verdict": word}, read
  first to last; the conditions are on computed quantities only (`tools/verdicts.py`);
- `parameters`: the section's own values (the divergence-floor inputs, C3's detectable effect,
  C5's two prefixes, C7's statistic and split, W2 (a)'s floor), the keys of `PARAMETERS`.

No verdict word is in code: while a section's verdicts are open, its report prints the
statistics and no verdict.
"""

from dataclasses import dataclass

from equipoise.experiments.protocol_files import PROTOCOL_DIRECTORY, Open, read_config

FLOOR_ONLY = "floor only"
"""The minimum-effect source of a metric without a pilot standard deviation."""
NO_PRIMARY = "none"
"""The primary metric of a secondary or descriptive section: none of its comparisons is
primary."""
QUESTIONS = (
    "c1",
    "c1_profile",
    "c2",
    "c3",
    "c4",
    "c5",
    "c5_prefixes",
    "c6",
    "c6_p90",
    "c7",
    "w2",
    "w3_ebt",
    "w3_autoregressive",
    "w4_ebt",
    "w4_autoregressive",
    "w5_ebt",
    "w5_autoregressive",
    "item25",
    "item10",
    "robustness",
)
"""The sections of the report, each with its own Holm family."""
PARAMETERS = {
    "c1_profile": {"divergence_floor"},
    "c2": {"divergence_floor"},
    "w3_ebt": {"divergence_floor"},
    "w3_autoregressive": {"divergence_floor"},
    "c3": {"detectable_effect"},
    "w4_ebt": {"detectable_effect"},
    "w4_autoregressive": {"detectable_effect"},
    "c5": {"sizes"},
    "c7": {"statistic", "split"},
    "w2": {"perplexity_floor"},
}
"""The parameter keys each section takes; the others take none."""
DIVERGENCE_INPUTS = {"model_gap", "held_out_sd"}
"""The inputs of `statistics.divergence_floor` per sample metric."""
C7_STATISTICS = ("lr_sensitivity",)
"""C7's per-seed statistic over the learning-rate grid: the learning-rate sensitivity of
[Wortsman] (`statistics.summaries.lr_sensitivity`; item 17)."""


@dataclass(frozen=True)
class QuestionRules:
    comparisons: tuple | Open
    primary_metric: tuple | Open
    """The metrics of the primary comparisons: one or more, () for `NO_PRIMARY`."""
    minimum_effect: dict | Open
    verdicts: tuple | Open
    parameters: dict | Open


@dataclass(frozen=True)
class ReportConfig:
    tier: str
    seeds_cap: int | Open
    """The most seeds per family the machine-time cap allows (item 1), for `seeds_for_power`."""
    not_converged: dict | Open
    """The "not converged" rule's δ and window (design.md section 4.9, item 18): {"delta": δ,
    "window": a fraction of a run's FLOPs}; while open, no comparison's conditional flag is
    computed."""
    questions: dict
    """`QuestionRules` by question, one per name of `QUESTIONS`."""

    def __post_init__(self) -> None:
        if set(self.questions) != set(QUESTIONS):
            raise ValueError(
                f"the report's questions are {sorted(QUESTIONS)}, not {sorted(self.questions)}"
            )
        if not isinstance(self.not_converged, Open):
            if set(self.not_converged) != {"delta", "window"}:
                raise ValueError("not_converged takes delta and window")
            if not 0 < self.not_converged["window"] <= 1 or self.not_converged["delta"] < 0:
                raise ValueError("not_converged: a window in (0, 1] and a delta of at least 0")
        for name, rules in self.questions.items():
            if not isinstance(rules.parameters, Open):
                unknown = set(rules.parameters) - PARAMETERS.get(name, set())
                if unknown:
                    raise ValueError(f"{name} takes no parameter {sorted(unknown)}")


def open_or(value, convert):
    """`Open(item)` for {"open": item}, else `convert(value)`."""
    if isinstance(value, dict) and set(value) == {"open"}:
        return Open(value["open"])
    return convert(value)


def primary_metrics(value) -> tuple:
    """One metric name, several, or `NO_PRIMARY` (none)."""
    names = (value,) if isinstance(value, str) else tuple(value)
    if not names or not all(isinstance(name, str) and name for name in names):
        raise ValueError(f"a primary metric is a name or a list of names, not {value!r}")
    return () if names == (NO_PRIMARY,) else names


def question_rules(table: dict) -> QuestionRules:
    converters = {
        "comparisons": tuple,
        "primary_metric": primary_metrics,
        "minimum_effect": dict,
        "verdicts": lambda rows: tuple(dict(row) for row in rows),
        "parameters": dict,
    }
    if set(table) != set(converters):
        raise ValueError(f"a question's rules have the fields {sorted(converters)}: {table}")
    return QuestionRules(
        **{name: open_or(table[name], convert) for name, convert in converters.items()}
    )


SOURCE_KNOBS = {"validation_bpc": None, "ngram_divergence": 1, "ncd": 1}
"""The knob at which each minimum-effect source is measured as the rules assume it: the
validation BPC at none (a likelihood), the sample divergences at knob 1, the entropy target's
profile of C1 (item 1)."""


def check_minimum_effect_sources(rules: "ReportConfig", pilot_metrics, pilot_knob) -> None:
    """Before the pilot: every minimum-effect source the rules name is one of the pilot's
    metrics, measured at the knob that source assumes (`SOURCE_KNOBS`); ValueError naming the
    section and the source otherwise. Open sources are not checked."""
    for name, question in rules.questions.items():
        if isinstance(question.minimum_effect, Open):
            continue
        for metric, source in question.minimum_effect.items():
            if source == FLOOR_ONLY:
                continue
            if source not in pilot_metrics:
                raise ValueError(
                    f"{name}: the minimum effect of {metric} takes the pilot's "
                    f"{source!r}, which the pilot does not measure ({pilot_metrics})"
                )
            knob = SOURCE_KNOBS.get(source)
            if knob is not None and pilot_knob != knob:
                raise ValueError(f"{name}: the pilot's {source} is measured at knob {pilot_knob},"
                                 f" not at knob {knob}, which the minimum effect of {metric} "
                                 "assumes")  # fmt: skip


REPORT_FILE = PROTOCOL_DIRECTORY / "text8_report.toml"
CONVERTERS = {
    "questions": lambda table: {name: question_rules(rules) for name, rules in table.items()},
}
FULL_REPORT, FULL_REPORT_SHA256 = read_config(ReportConfig, REPORT_FILE, CONVERTERS)
"""The full tier, read from `src/equipoise/protocol/text8_report.toml`, and the file's
SHA-256."""

FAST_VERDICTS = (
    {
        "when": {"superiority": True, "direction": "negative", "beyond_minimum_effect": True},
        "verdict": "EBT lower",
    },
    {
        "when": {"superiority": True, "direction": "positive", "beyond_minimum_effect": True},
        "verdict": "EBT higher",
    },
    {"when": {"equivalence": True}, "verdict": "equivalent"},
    {"when": {}, "verdict": "inconclusive"},
)
"""Test rows only: the words are placeholders, not the rules of item 1."""


def fast_rules(primary, minimum_effect: dict, parameters: dict | None = None):
    return QuestionRules(Open(19), primary_metrics(primary), minimum_effect, FAST_VERDICTS,
                         parameters or {})  # fmt: skip


FAST_DIVERGENCE = {
    "divergence_floor": {
        m: {"model_gap": 0.5, "held_out_sd": 0.01} for m in ("ngram_divergence", "ncd")
    }
}
SAMPLE_SOURCES = {"ngram_divergence": "ngram_divergence", "ncd": "ncd"}
DESCRIPTIVE = QuestionRules((), (), {}, (), {})
"""A descriptive section, as at the full tier: no comparison, so no test."""
FAST_REPORT = ReportConfig(
    tier="fast",
    seeds_cap=10,
    not_converged=Open(18),
    questions={
        "c1": fast_rules("test_bpc", {"test_bpc": "validation_bpc"}),
        "c1_profile": fast_rules(NO_PRIMARY, SAMPLE_SOURCES, FAST_DIVERGENCE),
        "c2": fast_rules(["ngram_divergence", "ncd"], SAMPLE_SOURCES, FAST_DIVERGENCE),
        "c3": fast_rules("fraction", {"fraction": "floor only"}, {"detectable_effect": 0.05}),
        "c4": fast_rules("ratio", {"ratio": "floor only"}),
        "c5": fast_rules("test_bpc", {"test_bpc": "validation_bpc"}, {"sizes": [20_000, 90_000]}),
        "c5_prefixes": fast_rules(NO_PRIMARY, {"test_bpc": "validation_bpc"}),
        "c6": fast_rules("median_seconds", {"median_seconds": "floor only"}),
        "c6_p90": fast_rules(NO_PRIMARY, {"p90_seconds": "floor only"}),
        "c7": fast_rules(
            "lr_sensitivity",
            {"lr_sensitivity": "floor only"},
            {"statistic": "lr_sensitivity", "split": "test"},
        ),
        "w2": fast_rules(
            ["perplexity_improvement", "distance_gain"],
            {"perplexity_improvement": "floor only", "distance_gain": "floor only"},
            {"perplexity_floor": 1 - 2**-0.01},
        ),
        **{
            f"w3_{family}": fast_rules(
                "ngram_divergence", {"ngram_divergence": "floor only"}, FAST_DIVERGENCE
            )
            for family in ("ebt", "autoregressive")
        },
        **{
            f"w4_{family}": fast_rules(
                "fraction", {"fraction": "floor only"}, {"detectable_effect": 0.05}
            )
            for family in ("ebt", "autoregressive")
        },
        **{
            f"w5_{family}": fast_rules("test_bpc", {"test_bpc": "validation_bpc"})
            for family in ("ebt", "autoregressive")
        },
        **dict.fromkeys(("item25", "item10", "robustness"), DESCRIPTIVE),
    },
)
"""Test values only. The comparisons are open, so each section's Holm family is provisional:
every comparison the section computes."""

REPORT_TIERS = {"full": FULL_REPORT, "fast": FAST_REPORT}
REPORT_SHA256 = {"full": FULL_REPORT_SHA256, "fast": None}
