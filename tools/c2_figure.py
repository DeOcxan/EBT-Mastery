"""The C2 figures of the v1.1 report: the quality-entropy curves and quality against inference
FLOPs (questions.md C2; design.md section 4.9, item 11; method.md section 25.7).

usage: python -m tools.c2_figure [--tier full] [--results results/text8/lm]
       [--metric ngram_divergence]

Reads the records of `c2` (`GenerationPoint`, `EntropyTargetRecord`), refusing records of more
than one code fingerprint, data SHA-256 or protocol value, or of other values than the tier's
(`tools/report_records.check_sources`), and writes to <results>/<tier>/report/figures/, one
panel per mark (a mean is over the seeds of one mark, never across marks):

- c2_quality_entropy.png: per mark, family and knob, the sample metric against the entropy of
  the samples over the temperature grid, each seed a thin line and the mean over seeds a thick
  one; the entropy target of held-out text (the validation split) as a vertical line, with the
  interquartile band of the held-out per-sample entropies as a vertical band;
- c2_quality_flops.png: per mark and family, the sample metric at the entropy target against
  the generation FLOPs per character (log scale), each seed a thin line over the knobs and the
  mean over seeds a thick one, with the uncached generation FLOPs of the same samples as a
  dashed comparison line (design.md section 4.9, item 16).

Both are byte-identical for the same records (Agg, fixed size and resolution, no software
metadata, as the v1.0 figures).
"""

import argparse
import math
from collections.abc import Sequence
from pathlib import Path

from equipoise.experiments.evaluation_config import EVALUATION_TIERS
from equipoise.experiments.protocol_config import TIERS
from equipoise.experiments.records_evaluation import EntropyTargetRecord, GenerationPoint
from equipoise.experiments.records_v11 import listed_records, read_record
from tools.palette import TEXT
from tools.report_common import DISPLAY_NAMES, plt, style
from tools.report_records import check_sources

FAMILIES = ("autoregressive", "ebt")
COLORS = {"autoregressive": "#3b6ea5", "ebt": "#c0552f"}
SAMPLE_METRICS = ("ngram_divergence", "ncd")
DPI = 150


def read_c2(stage: Path, tier: str) -> tuple[list[GenerationPoint], EntropyTargetRecord]:
    """The C2 points and the entropy target of `stage` (<results>/<tier>/c2), checked by
    `check_sources` against the tier. ValueError without a target or with grids that differ."""
    records = listed_records(stage)
    check_sources({"text8_eval": records}, TIERS[tier], EVALUATION_TIERS[tier])
    points = [r for _, r in records if isinstance(r, GenerationPoint)]
    target_path = stage / "entropy_target.json"
    if not target_path.exists():
        raise ValueError(f"{target_path} is missing: run c2 first")
    target = read_record(target_path, EntropyTargetRecord)
    grids = {tuple(p["temperature"] for p in r.curve) for r in points}
    if len(grids) > 1:
        raise ValueError(f"the C2 records hold more than one temperature grid: {sorted(grids)}")
    return points, target


def mean_line(lines: Sequence[Sequence[tuple[float, float]]]) -> list[tuple[float, float]]:
    """The pointwise mean of lines at each x that every line has."""
    xs = sorted({x for line in lines for x, _ in line})
    points = []
    for x in xs:
        values = [y for line in lines for lx, y in line if lx == x]
        if len(values) == len(lines):
            points.append((x, math.fsum(values) / len(values)))
    return points


def mean_curve(curves: Sequence[list], metric: str) -> list[tuple[float, float]]:
    """At each temperature of the common grid where every curve is defined, the mean entropy
    and the mean of `metric` over the curves."""
    points = []
    for index in range(len(curves[0]) if curves else 0):
        at = [curve[index] for curve in curves]
        if all(point[metric] is not None for point in at):
            points.append(
                (
                    math.fsum(p["entropy"] for p in at) / len(at),
                    math.fsum(p[metric] for p in at) / len(at),
                )
            )
    return points


def quality_entropy(points, target, metric: str, path: Path) -> None:
    """Per mark (a row) and family (a column), the quality-entropy curves of every knob."""
    knobs, marks = sorted({p.knob for p in points}), sorted({p.mark for p in points})
    figure, axes = plt.subplots(
        len(marks), len(FAMILIES), figsize=(10, 4 * len(marks)), squeeze=False
    )
    for row, mark in zip(axes, marks, strict=True):
        for axis, family in zip(row, FAMILIES, strict=True):
            own = [p for p in points if (p.mark, p.family) == (mark, family)]
            entropy_panel(axis, own, target, metric, knobs, COLORS[family])
            axis.set_title(f"{DISPLAY_NAMES[family]}, mark {mark}", color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=DPI, metadata={"Software": None})
    plt.close(figure)


def entropy_panel(axis, points, target, metric: str, knobs: list[int], color: str) -> None:
    """The curves of one family at one mark: per knob each seed thin, the mean over the seeds
    thick."""
    style(axis)
    axis.axvspan(target.lower_quartile, target.upper_quartile, color="#dddddd", zorder=0)
    axis.axvline(target.mean, color=TEXT, linewidth=1)
    for knob_index, knob in enumerate(knobs):
        own = sorted((p for p in points if p.knob == knob), key=lambda p: p.seed)
        alpha = 0.4 + 0.6 * (knob_index + 1) / len(knobs)
        for point in own:
            line = [(c["entropy"], c[metric]) for c in point.curve if c[metric] is not None]
            if line:
                axis.plot(*zip(*line, strict=True), color=color, linewidth=0.6, alpha=alpha)
        mean = mean_curve([point.curve for point in own], metric)
        if mean:
            axis.plot(
                *zip(*mean, strict=True),
                color=color,
                linewidth=2.2,
                alpha=alpha,
                label=f"knob {knob}",
            )
    axis.set_xlabel("entropy of the samples (bits per character)")
    axis.set_ylabel(DISPLAY_NAMES[metric])
    axis.legend(frameon=False, fontsize=8)


def quality_flops(points, metric: str, path: Path) -> None:
    """Per mark (a panel), each family's quality at the entropy target against the generation
    FLOPs per character over the knobs."""
    marks = sorted({p.mark for p in points})
    figure, axes = plt.subplots(1, len(marks), figsize=(6 * len(marks), 4), squeeze=False)
    for axis, mark in zip(axes[0], marks, strict=True):
        style(axis)
        for family in FAMILIES:
            own = [
                p for p in points
                if (p.mark, p.family) == (mark, family) and getattr(p, metric) is not None
            ]  # fmt: skip
            flops_lines(axis, own, metric, family)
        axis.set_xscale("log")
        axis.set_title(f"mark {mark}", color=TEXT)
        axis.set_xlabel("generation FLOPs per character")
        axis.set_ylabel(f"{DISPLAY_NAMES[metric]} at the entropy target")
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=DPI, metadata={"Software": None})
    plt.close(figure)


def flops_lines(axis, points, metric: str, family: str) -> None:
    """One family at one mark: each seed thin over the knobs, the mean over the seeds thick, and
    the mean at the uncached FLOPs of the same samples dashed."""
    seeds = sorted({p.seed for p in points})
    lines, uncached = [], []
    for seed in seeds:
        own = [p for p in points if p.seed == seed]
        line = sorted((p.generation_flops_per_character, getattr(p, metric)) for p in own)
        lines.append(line)
        uncached.append(sorted((p.uncached_flops_per_character, getattr(p, metric)) for p in own))
        axis.plot(*zip(*line, strict=True), color=COLORS[family], linewidth=0.6)
    mean = mean_line(lines)
    if mean:
        axis.plot(
            *zip(*mean, strict=True),
            color=COLORS[family],
            linewidth=2.2,
            label=DISPLAY_NAMES[family],
        )
    mean = mean_line(uncached)
    if mean:
        axis.plot(
            *zip(*mean, strict=True),
            color=COLORS[family],
            linewidth=1.2,
            linestyle="--",
            label=f"{DISPLAY_NAMES[family]}, uncached",
        )


def draw(
    tier_results: Path, tier: str, metric: str = SAMPLE_METRICS[0], directory: Path | None = None
) -> list[Path]:
    """Both figures of `tier_results` (<results>/<tier>), in `directory` (by default its
    report/figures/); their paths."""
    if metric not in SAMPLE_METRICS:
        raise ValueError(f"the C2 figures show one of {SAMPLE_METRICS}, not {metric!r}")
    points, target = read_c2(tier_results / "c2", tier)
    directory = tier_results / "report" / "figures" if directory is None else directory
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / "c2_quality_entropy.png", directory / "c2_quality_flops.png"]
    quality_entropy(points, target, metric, paths[0])
    quality_flops(points, metric, paths[1])
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tier", default="full", choices=("full", "fast"))
    parser.add_argument("--results", type=Path, default=Path("results/text8/lm"))
    parser.add_argument("--metric", default=SAMPLE_METRICS[0], choices=SAMPLE_METRICS)
    args = parser.parse_args(argv)
    for path in draw(args.results / args.tier, args.tier, args.metric):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
