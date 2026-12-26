"""Sampling of text from every family (method.md section 25.2).

Every character that enters a metric is drawn by `categorical_draw`: the softmax and the draw in
float64 on the CPU (docs/numerics.md), at a temperature. A `Sampler` generates N sequences of
length L after a prompt at a temperature and a knob value (`generate`, what C6 times), scores the
generated characters with the family's own score (`own_score`, timed separately as a C3 cost),
and does both in `sample`. Its FLOPs (`compute/flops.py`) are split into generation and own
score, with the FLOPs the uncached generation of the authors' `inference/nlp/generate_text.py`
would take as a comparison. The knob is best-of-N for the autoregressive model and the number of
thinking steps for the EBT (design.md section 2.1). Each family runs in its best exact
implementation (design.md section 4.9, item 16): the autoregressive model with its key-value
cache, the EBT with its cached observed stream, thinking on the newest prediction only.

The whole sequence lies within the context: the prompt and the first L - 1 generated characters
must fit, since the cache and the EBT's positions do not slide.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from equipoise.compute.flops import (
    autoregressive_generation_flops,
    ebt_cached_generation_flops,
    ebt_score_flops,
    ebt_uncached_generation_flops,
)
from equipoise.config import STEP_TOKENS, InferenceConfig
from equipoise.energy.thinking import ThinkingLoop
from equipoise.inference.best_of_n import choose
from equipoise.inference.kv_cache import (
    KeyValueCache,
    NewestPredictionEnergy,
    ObservedStreamCache,
)
from equipoise.inference.likelihood import (
    InitialFn,
    log_probabilities,
    negative_log_likelihood,
    require_no_langevin,
)
from equipoise.models.text_transformer import CausalTransformer, TextEnergy


def categorical_draw(logits: Tensor, temperature: float, generator: torch.Generator) -> Tensor:
    """One index per row of `logits` (rows, V), drawn from softmax(logits / temperature) in
    float64 on the CPU with the CPU `generator`; (rows, 1) int64 on the CPU. ValueError for a
    temperature that is not positive."""
    if not temperature > 0:
        raise ValueError(f"the temperature must be positive, not {temperature}")
    probabilities = (logits.cpu().double() / temperature).softmax(dim=-1)
    return torch.multinomial(probabilities, 1, generator=generator)


def sequence_cost(scores: Tensor) -> Tensor:
    """A candidate's own cost from its own scores at each scored position (..., L): their mean
    over the positions, lower is better. The one rule of best-of-N by a family's own score, used
    by the autoregressive sampler's knob and by C3's choice (design.md section 4.9, item 13,
    owner 2026-12-01): the mean log-probability per token of [Codex] section 3.3. Among
    candidates of equal length it chooses as the sum would."""
    return scores.mean(dim=-1)


@dataclass
class Generated:
    """The sequences of one `generate` call, on the CPU, without their own score."""

    sequences: Tensor
    """(N, L) generated character indices, without the prompt."""
    nll: Tensor | None
    """(N, L) for the autoregressive model: the negative log-likelihood in nats of each drawn
    character, from the logits it was drawn from (its best-of-N knob needs it); None for the
    EBT."""
    generation_flops: int
    """Executed matrix-product FLOPs of drawing the sequences."""
    uncached_generation_flops: int
    """The generation FLOPs of recomputing the whole sequence for every character, the setup of
    the authors' `inference/nlp/generate_text.py`, computed analytically as a comparison."""


@dataclass(frozen=True)
class Score:
    """A family's own score of characters and its FLOPs."""

    values: Tensor
    """Float64 on the CPU, lower is better."""
    flops: int


@dataclass
class Samples:
    """The result of one `sample` call, on the CPU."""

    sequences: Tensor
    """(N, L) generated character indices, without the prompt."""
    scores: Tensor
    """(N, L) the family's own score at each generated position j, float64, lower is better.
    For the autoregressive model, the negative log-likelihood in nats of the character drawn at
    j. For the EBT, the final-step energy of the optimized prediction at j given the characters
    before j: the character drawn at j enters only the scores of later positions, through their
    context, not its own, and the last generated character enters no score (the quantity of
    the authors' self-verification; the energy at one-hot characters, untrained in S2, is not
    used). A sequence's cost is their mean, `sequence_cost` (design.md section 4.9, item 13)."""
    generation_flops: int
    score_flops: int
    """Executed matrix-product FLOPs of the own score (0 when it comes from the generation)."""
    uncached_generation_flops: int

    @property
    def flops(self) -> int:
        """Generation and own score."""
        return self.generation_flops + self.score_flops


def check_request(prompt: Tensor, count: int, length: int, knob: int, context: int) -> None:
    """ValueError for a call whose sequence does not fit the context or whose sizes are not
    positive."""
    if prompt.dim() != 1 or len(prompt) < 1:
        raise ValueError("the prompt is a non-empty sequence of character indices")
    if count < 1 or length < 1 or knob < 1:
        raise ValueError("count, length and knob must be positive")
    if len(prompt) + length - 1 > context:
        raise ValueError(
            f"a prompt of {len(prompt)} and {length} characters exceed the context of {context}"
        )


class Sampler(ABC):
    """Generates `count` sequences of `length` characters after `prompt` (P,) at `temperature`
    and knob value `knob`, every random draw from `generator` (a CPU generator), and scores them
    with the family's own score. `sample` is `generate` followed by `own_score`."""

    context: int

    @abstractmethod
    def draw(
        self,
        prompt: Tensor,
        count: int,
        length: int,
        temperature: float,
        knob: int,
        generator: torch.Generator,
    ) -> Generated:
        """The family's generation; called by `generate` after the request is checked."""

    @abstractmethod
    def own_score(self, prompt: Tensor, generated: Generated, generator: torch.Generator) -> Score:
        """The own score (N, L) of the generated characters, with its FLOPs."""

    def generate(
        self,
        prompt: Tensor,
        count: int,
        length: int,
        temperature: float,
        knob: int,
        generator: torch.Generator,
    ) -> Generated:
        """The sequences alone, without the own score (what C6 times)."""
        check_request(prompt, count, length, knob, self.context)
        return self.draw(prompt, count, length, temperature, knob, generator)

    def sample(
        self,
        prompt: Tensor,
        count: int,
        length: int,
        temperature: float,
        knob: int,
        generator: torch.Generator,
    ) -> Samples:
        """`generate`, then `own_score` from the same generator."""
        generated = self.generate(prompt, count, length, temperature, knob, generator)
        score = self.own_score(prompt, generated, generator)
        return Samples(
            generated.sequences,
            score.values,
            generated.generation_flops,
            score.flops,
            generated.uncached_generation_flops,
        )


def ebt_score(
    model: TextEnergy,
    loop: ThinkingLoop,
    initial: InitialFn,
    inference: InferenceConfig,
    tokens: Tensor,
    generator: torch.Generator,
) -> Score:
    """The final energy (N, T - 1) of every prediction over the context `tokens[:, :-1]` (N, T):
    `inference.steps` thinking steps from initial logits drawn with `generator`, then the energy
    of the final candidate at each position. Column j - 1 scores the prediction of character j
    given the characters before it, so the last character of `tokens` enters no column, and
    character j enters only the columns after j - 1, through their context (design.md section
    4.9, item 13). ValueError for Langevin noise (`langevin_std` > 0): the thinking loop would
    draw it from the global generator, unseeded per chunk; refused, as `EBTSampler.draw` refuses
    it, until the σ = 3 evaluation (design.md section 4.9, item 27, stage `t27`) passes a seeded
    generator of its own."""
    require_no_langevin(inference)
    context = tokens[:, :-1]
    rows, length = context.shape
    start = initial(rows, length, generator).to(context.device)
    trajectory = loop.infer(model, context, start, inference, None, final_energy=True)
    flops = ebt_score_flops(model.config, loop.config, rows, tokens.shape[1], inference.steps)
    return Score(trajectory.final_energy.cpu().double(), flops)


@dataclass
class AutoregressiveSampler(Sampler):
    """The causal transformer's sampler. The knob is best-of-N: each returned sequence is the
    one of `knob` drawn sequences with the lowest mean negative log-likelihood per character
    (`sequence_cost`, `best_of_n.choose`).
    With `cache` the key-value cache is used (`inference/kv_cache.py`); without it, every
    character recomputes the whole sequence. The own score of a character is its negative
    log-likelihood from the logits it was drawn from, which the generation computes."""

    model: CausalTransformer
    context: int
    cache: bool = True

    def draw(self, prompt, count, length, temperature, knob, generator) -> Generated:
        device = next(self.model.parameters()).device
        rows, size = count * knob, len(prompt)
        tokens = prompt.to(device).repeat(rows, 1)
        cache = KeyValueCache(self.model, size + length - 1) if self.cache else None
        nll = []
        with torch.no_grad():
            for index in range(length):
                if cache is None:
                    logits = self.model(tokens)[:, -1]
                elif index == 0:
                    logits = cache.prefill(tokens)
                else:
                    logits = cache.step(tokens[:, -1])
                chosen = categorical_draw(logits, temperature, generator)
                nll.append(negative_log_likelihood(log_probabilities(logits.cpu()), chosen[:, 0]))
                tokens = torch.cat((tokens, chosen.to(device=device, dtype=tokens.dtype)), dim=1)
        sequences, scores = tokens[:, size:].cpu(), torch.stack(nll, dim=1)
        if knob > 1:
            index = choose(sequence_cost(scores.view(count, knob, length)))
            rows_chosen = torch.arange(count) * knob + index
            sequences, scores = sequences[rows_chosen], scores[rows_chosen]
        config = self.model.config
        generation = autoregressive_generation_flops(config, rows, size, length, self.cache)
        uncached = autoregressive_generation_flops(config, rows, size, length, False)
        return Generated(sequences, scores, generation, uncached)

    def own_score(self, prompt: Tensor, generated: Generated, generator: torch.Generator) -> Score:
        return Score(generated.nll, 0)


@dataclass
class EBTSampler(Sampler):
    """The EBT's sampler. The knob is the number of thinking steps: each character is drawn from
    the final logits of the newest prediction after `knob` steps from fresh N(0, 1) initial logits,
    with every other setting of the evaluated inference `evaluated` (`dataclasses.replace`). The
    own score is computed over the finished sequence (`ebt_score`): at each generated position,
    the final-step energy after `evaluated.steps` steps of the optimized prediction given the
    characters before it; the drawn character itself is not scored at its position, and the
    last generated character enters no score.

    With `incremental` (the default, the best exact implementation) the observed stream is
    cached (`ObservedStreamCache`) and the steps run on the newest prediction alone
    (`NewestPredictionEnergy`). Without it, every character recomputes the whole sequence, the
    reference path: its earlier positions start from zero logits and are discarded, so that both
    paths draw the same numbers (one (count, 1, V) draw of initial logits per character)."""

    model: TextEnergy
    loop: ThinkingLoop
    initial: InitialFn
    evaluated: InferenceConfig
    context: int
    incremental: bool = True

    def draw(self, prompt, count, length, temperature, knob, generator) -> Generated:
        require_no_langevin(self.evaluated)
        config, thinking = self.model.config, self.loop.config
        device = next(self.model.parameters()).device
        size = len(prompt)
        tokens = prompt.to(device).repeat(count, 1)
        inference = replace(self.evaluated, steps=knob)
        cache = None
        if self.incremental:
            cache = ObservedStreamCache(self.model, STEP_TOKENS + size + length - 1)
            newest_energy = NewestPredictionEnergy(self.model, cache)
        for index in range(length):
            newest = self.initial(count, 1, generator).to(device)
            if cache is not None:
                cache.extend(tokens if index == 0 else tokens[:, -1:])
                trajectory = self.loop.infer(newest_energy, None, newest, inference)
            else:
                earlier = newest.new_zeros(count, tokens.shape[1] - 1, config.vocabulary)
                start = torch.cat((earlier, newest), dim=1)
                trajectory = self.loop.infer(self.model, tokens, start, inference)
            chosen = categorical_draw(trajectory.candidates[-1][:, -1], temperature, generator)
            tokens = torch.cat((tokens, chosen.to(device=device, dtype=tokens.dtype)), dim=1)
        uncached = ebt_uncached_generation_flops(config, thinking, count, size, length, knob)
        if self.incremental:
            generation = ebt_cached_generation_flops(config, count, size, length, knob)
        else:
            generation = uncached
        return Generated(tokens[:, size:].cpu(), None, generation, uncached)

    def own_score(self, prompt: Tensor, generated: Generated, generator: torch.Generator) -> Score:
        device = next(self.model.parameters()).device
        count = len(generated.sequences)
        tokens = torch.cat(
            (prompt.repeat(count, 1).to(device), generated.sequences.to(device, prompt.dtype)),
            dim=1,
        )
        score = ebt_score(self.model, self.loop, self.initial, self.evaluated, tokens, generator)
        return Score(score.values[:, len(prompt) - 1 :], score.flops)
