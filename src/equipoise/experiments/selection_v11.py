"""The `c3` stage of text8_eval: C3 and W4, self-scoring (questions.md C3; method.md sections
23.7 and 26.7).

Per checkpoint and prompt, N candidates are drawn by `Sampler.generate` at the C3 temperature
and knob, and scored by the family's own score, `Sampler.own_score` (item 13): for the
autoregressive model the negative log-likelihood from the generation (item 16), for the EBT the
final-step energy, both on the model's device. Each candidate's per-character scores are reduced
to their mean (`inference.sampling.sequence_cost`, item 13, the rule of the autoregressive
knob as well), and the candidates are chosen by these costs alone
(`inference/best_of_n.choose`): the n-gram model and the judge never select (Q4). The judge of
item 8 then only evaluates the candidates, so that the chosen candidate is compared with a random
and with the oracle one (`metrics.selection.self_selection`). The same own score is timed apart
(`metrics.latency.time_own_score`), a cost of C3 (design.md section 4.9, item 16).
"""

import dataclasses
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from equipoise.experiments.evaluation_config import EvaluationConfig
from equipoise.experiments.evaluation_v11 import Checkpoint, Item, evaluated, load
from equipoise.experiments.records_evaluation import SelectionResult
from equipoise.experiments.text8_setup import StageContext
from equipoise.inference.best_of_n import choose
from equipoise.inference.sampling import sequence_cost
from equipoise.metrics.latency import time_own_score
from equipoise.metrics.ngram import build_ngram
from equipoise.metrics.selection import self_selection
from equipoise.runtime.seeding import make_generator
from equipoise.tasks.sampling_adapters import SAMPLING
from equipoise.tasks.text8 import Text8Data

Judge = Callable[[torch.Tensor], torch.Tensor]
"""Errors (prompts, N), lower is better, of candidates (prompts, N, L)."""


def ngram_judge(context: StageContext, evaluation: EvaluationConfig, data: Text8Data) -> Judge:
    """The bits per character of each candidate under the character n-gram model of the training
    split, of order `judge_ngram_order` (item 8). ValueError, before any work, if the model's
    discount is 0 at an order above 1: an unseen continuation would then get probability 0 and
    an infinite error (the n-gram rule of 26 November 2026, `metrics/ngram.py`, is unchanged)."""
    tokens = context.vocabulary.encode(data.train).numpy()
    model = build_ngram(tokens, evaluation.judge_ngram_order, context.protocol.model.vocabulary)
    zero = [level.order for level in model.levels if level.order > 1 and level.discount == 0]
    if zero:
        raise ValueError(
            f"the judge's {evaluation.judge_ngram_order}-gram model has a discount of 0 at the "
            f"orders {zero}: an unseen continuation would get probability 0 and an infinite "
            "error; choose another judge order (item 8)"
        )

    def judge(candidates: torch.Tensor) -> torch.Tensor:
        errors = [
            [model.bits_per_character(np.asarray(candidate)) for candidate in row]
            for row in candidates
        ]
        return torch.tensor(errors, dtype=torch.float64)

    return judge


JUDGES: dict[str, Callable[[StageContext, EvaluationConfig, Text8Data], Judge]] = {
    "ngram_bpc": ngram_judge
}
"""How better candidates can be judged (item 8)."""


def c3_items(
    context: StageContext,
    evaluation: EvaluationConfig,
    checkpoints: Sequence[Checkpoint],
    results: Path,
    data: Text8Data,
) -> list[Item]:
    protocol = context.protocol
    if evaluation.c3_judge not in JUDGES:
        raise ValueError(f"no C3 judge {evaluation.c3_judge!r}")
    judge = JUDGES[evaluation.c3_judge](context, evaluation, data)
    prompts = [context.vocabulary.encode(prompt) for prompt in evaluation.c3_prompts]
    count, length = evaluation.c3_candidates, evaluation.sample_length
    knob = evaluation.c3_knob
    precision = str(torch.get_default_dtype())

    def evaluate(checkpoint: Checkpoint) -> SelectionResult:
        built, seeds = load(context, checkpoint)
        sampler = SAMPLING[checkpoint.family].sampler(built, protocol.context_length)
        generator = make_generator(seeds["samples"])
        # One generator of the own score for all prompts: their noise draws are independent.
        scoring = make_generator(seeds["validation"])
        candidates, costs, first = [], [], None
        for prompt in prompts:
            generated = sampler.generate(
                prompt, count, length, evaluation.c3_temperature, knob, generator
            )
            first = first or (prompt, generated)
            score = sampler.own_score(prompt, generated, scoring)
            costs.append(sequence_cost(score.values))
            candidates.append(generated.sequences)
        costs = torch.stack(costs)
        chosen = choose(costs)  # the own score alone selects (Q4)
        # The judge only evaluates, after the choice.
        selection = self_selection(torch.stack(candidates), costs, judge)
        timing = time_own_score(
            sampler, *first, knob, warmup=evaluation.own_score_warmup_calls,
            repeats=evaluation.own_score_repeats, seed=seeds["validation"],
            device=context.device, precision=precision,
        )  # fmt: skip
        return SelectionResult(
            str(checkpoint.family), checkpoint.seed, checkpoint.mark, len(prompts), count,
            chosen.tolist(), selection.chosen, selection.random, selection.oracle,
            selection.fraction, dataclasses.asdict(timing), *evaluated(context, checkpoint),
            *context.stamp.fields(),
        )  # fmt: skip

    return [
        (
            checkpoint.directory(results, "c3").with_suffix(".json"),
            lambda c=checkpoint: evaluate(c),
            checkpoint,
        )
        for checkpoint in checkpoints
    ]
