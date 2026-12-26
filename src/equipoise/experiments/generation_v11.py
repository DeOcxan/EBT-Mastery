"""The generation stages of text8_eval: `c2` (C2 and W3) and `c6` (C6), method.md section 23.7.

`c2`, per (family, seed, mark, knob): the quality-entropy curve over the temperature grid
(`entropy_curve`, so the curve always exists), the temperature whose entropy matches held-out
text by bisection between the neighbouring grid points that bracket it (`temperature_on_curve`,
with the tolerance and iterations of item 11),
the n-gram divergence and the NCD to the held-out reference at the target and along the curve,
the generation, own-score and uncached-comparison FLOPs per character, and every sample in a file
whose SHA-256 is in the record. The entropy target is computed once from the validation split and
cached.

`c6`, per (family, seed, mark, point, batch size): the time of `Sampler.generate` alone
(`metrics.latency`) at the timing temperature `c6_temperature`, never the own score, with the
conditions of every timing. Point 1 is knob 1; point 2 is the smallest knob of C2's grid whose
C2 record reaches the quality level (item 16), read from `c2`'s records, so `c6` refuses until
`c2` is complete and current for the same checkpoints; a point 2 no knob reaches is recorded with
no knob and no timing. C6 needs an idle machine (design.md section 5).
"""

import dataclasses
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from equipoise.experiments.evaluation_config import EvaluationConfig
from equipoise.experiments.evaluation_v11 import Checkpoint, Item, evaluated, load
from equipoise.experiments.records_evaluation import (
    EntropyTargetRecord,
    GenerationPoint,
    LatencyResult,
)
from equipoise.experiments.records_v11 import checked_record, reusable, write_record
from equipoise.experiments.sample_quality import (
    SAMPLE_METRICS,
    reference_windows,
    sample_metrics,
    texts,
)
from equipoise.experiments.text8_setup import StageContext, runtime
from equipoise.inference.temperature import (
    Request,
    SearchOutcome,
    draw,
    entropy_curve,
    entropy_target,
    temperature_on_curve,
)
from equipoise.metrics.latency import throughput, time_to_first_character
from equipoise.runtime.files import write_atomically
from equipoise.runtime.seeding import make_generator
from equipoise.tasks.sampling_adapters import SAMPLING
from equipoise.tasks.text8 import Text8Data


def cached_target(
    context: StageContext, evaluation: EvaluationConfig, results: Path
) -> EntropyTargetRecord:
    """The entropy of held-out text cut to the sample length, from the validation split
    (design.md section 4.9, item 11), computed once and cached in `c2/entropy_target.json`."""
    path = results / "c2" / "entropy_target.json"
    cached = reusable(path, context.stamp, context.identity, None)
    if cached is not None:
        return cached
    length = evaluation.sample_length
    tokens = context.vocabulary.encode(context.validation)
    target = entropy_target(tokens, length, context.protocol.model.vocabulary)
    record = EntropyTargetRecord(
        length, target.mean, target.lower_quartile, target.upper_quartile, target.slices,
        runtime(context.device, None), *context.stamp.fields(),
    )  # fmt: skip
    write_record(path, record)
    return record


def reference_rows(
    context: StageContext, evaluation: EvaluationConfig, data: Text8Data
) -> torch.Tensor:
    """The held-out rows the samples are compared with (item 8): as many random non-overlapping
    windows of the sample length of `reference_split` as there are samples (`sample_count`), from
    the declared seed (`sample_quality.reference_windows`)."""
    if evaluation.reference_split not in ("validation", "test"):
        raise ValueError(f"no held-out split {evaluation.reference_split!r}")
    tokens = context.vocabulary.encode(getattr(data, evaluation.reference_split))
    (rows,) = reference_windows(tokens, evaluation.sample_count, evaluation.sample_length)
    return rows


def c2_items(
    context: StageContext,
    evaluation: EvaluationConfig,
    checkpoints: Sequence[Checkpoint],
    results: Path,
    data: Text8Data,
) -> list[Item]:
    protocol = context.protocol
    target = cached_target(context, evaluation, results)
    reference = reference_rows(context, evaluation, data)
    prompt = context.vocabulary.encode(evaluation.prompt)
    vocabulary = protocol.model.vocabulary

    def quality(sequences: torch.Tensor) -> dict:
        return sample_metrics(
            SAMPLE_METRICS, evaluation, context.vocabulary, vocabulary, sequences, reference
        )

    def evaluate(checkpoint: Checkpoint, knob: int, path: Path) -> GenerationPoint:
        built, seeds = load(context, checkpoint)
        sampler = SAMPLING[checkpoint.family].sampler(built, protocol.context_length)
        length, count = evaluation.sample_length, evaluation.sample_count
        request = Request(prompt, count, length, knob, seeds["samples"])
        points = entropy_curve(sampler, evaluation.temperature_grid, request, vocabulary)
        search = temperature_on_curve(
            sampler, target.mean, request, vocabulary, points,
            tolerance=evaluation.temperature_tolerance,
            max_iterations=evaluation.temperature_iterations,
        )  # fmt: skip
        sections = [
            {"temperature": point.temperature, "texts": texts(point.samples.sequences,
                                                              context.vocabulary)}
            for point in points
        ]  # fmt: skip
        at_target = dict.fromkeys(SAMPLE_METRICS)
        if search.outcome is SearchOutcome.FOUND:
            sequences = draw(sampler, request, search.temperature).sequences
            at_target = quality(sequences)
            sections.insert(0, {"temperature": search.temperature, "target": True,
                                "texts": texts(sequences, context.vocabulary)})  # fmt: skip
        samples_path = path.with_suffix(".samples.jsonl")
        payload = "".join(json.dumps(section, sort_keys=True) + "\n" for section in sections)
        samples_path.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(samples_path, lambda file: file.write(payload.encode()))
        flops = points[0].samples
        # The own score, once, for its FLOPs: the curve and the search generate only.
        score = sampler.own_score(prompt, flops, make_generator(request.seed))
        characters = count * length
        return GenerationPoint(
            str(checkpoint.family), checkpoint.seed, checkpoint.mark, knob,
            str(search.outcome), search.temperature, search.entropy,
            [list(pair) for pair in search.evaluations], at_target["ngram_divergence"],
            at_target["ncd"],
            [{"temperature": p.temperature, "entropy": p.entropy,
              **quality(p.samples.sequences)} for p in points],
            flops.generation_flops / characters, score.flops / characters,
            flops.uncached_generation_flops / characters,
            samples_path.relative_to(results).as_posix(),
            hashlib.sha256(payload.encode()).hexdigest(), *evaluated(context, checkpoint),
            *context.stamp.fields(),
        )  # fmt: skip

    items = []
    for checkpoint in checkpoints:
        for knob in evaluation.c2_knobs:
            path = checkpoint.directory(results, "c2") / f"knob-{knob}.json"
            items.append((path, lambda c=checkpoint, k=knob, p=path: evaluate(c, k, p), checkpoint))
    return items


def check_quality_level(evaluation: EvaluationConfig) -> None:
    """Before any work: the quality level names a sample metric of C2's records."""
    metric = evaluation.quality_level["metric"]
    if metric not in SAMPLE_METRICS:
        raise ValueError(
            f"the quality level's metric {metric!r} is not a sample metric of C2 "
            f"({list(SAMPLE_METRICS)})"
        )


def quality_knob(
    context: StageContext, evaluation: EvaluationConfig, checkpoint: Checkpoint, results: Path
) -> int | None:
    """The smallest knob of C2's grid whose C2 record reaches the quality level (item 16), or
    None; ValueError while `c2` is not complete and current for `checkpoint`, naming each field
    for a C2 record written with other protocol values than those C2 depends on now."""
    level = evaluation.quality_level
    values = context.protocol.values("c2") | evaluation.values("c2")
    expected = dataclasses.replace(context.stamp, protocol=values)
    then = "run c2 again: c6 takes its knob from c2's records"
    reached = []
    for knob in evaluation.c2_knobs:
        path = checkpoint.directory(results, "c2") / f"knob-{knob}.json"
        record = checked_record(path, expected, then)
        if record is None:
            raise ValueError(
                f"{path} is missing or stale: c6 needs c2 complete and current for its checkpoints"
            )
        value = getattr(record, level["metric"])
        if value is not None and value <= level["value"]:
            reached.append(knob)
    return min(reached) if reached else None


def c6_items(
    context: StageContext,
    evaluation: EvaluationConfig,
    checkpoints: Sequence[Checkpoint],
    results: Path,
    data: Text8Data,
) -> list[Item]:
    protocol = context.protocol
    check_quality_level(evaluation)
    knobs = {
        (c.family, c.seed, c.mark): quality_knob(context, evaluation, c, results)
        for c in checkpoints
    }
    prompt = context.vocabulary.encode(evaluation.prompt)
    precision = str(torch.get_default_dtype())

    def evaluate(checkpoint: Checkpoint, point: int, batch: int) -> LatencyResult:
        knob = 1 if point == 1 else knobs[checkpoint.family, checkpoint.seed, checkpoint.mark]
        if knob is None:
            return LatencyResult(
                str(checkpoint.family), checkpoint.seed, checkpoint.mark, point, None, batch,
                None, None, *evaluated(context, checkpoint), *context.stamp.fields(),
            )  # fmt: skip
        built, seeds = load(context, checkpoint)
        sampler = SAMPLING[checkpoint.family].sampler(built, protocol.context_length)
        options = {
            "temperature": evaluation.c6_temperature, "warmup": evaluation.c6_warmup_calls,
            "repeats": evaluation.c6_timed_calls, "seed": seeds["samples"],
            "device": context.device, "precision": precision,
        }  # fmt: skip
        first = time_to_first_character(sampler, prompt, batch, knob, **options)
        rate = throughput(sampler, prompt, batch, evaluation.c6_characters, knob, **options)
        return LatencyResult(
            str(checkpoint.family), checkpoint.seed, checkpoint.mark, point, knob, batch,
            dataclasses.asdict(first), dataclasses.asdict(rate), *evaluated(context, checkpoint),
            *context.stamp.fields(),
        )  # fmt: skip

    return [
        (
            checkpoint.directory(results, "c6") / f"point-{point}-batch-{batch}.json",
            lambda c=checkpoint, p=point, b=batch: evaluate(c, p, b),
            checkpoint,
        )
        for checkpoint in checkpoints
        for point in (1, 2)
        for batch in evaluation.c6_batch_sizes
    ]
