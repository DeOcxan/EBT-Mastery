"""Entropy matching: the temperature at which a family's samples reach the entropy of held-out
text (design.md section 4.9, item 11; method.md sections 25.3 and 25.4).

The entropy of a sample is its unigram entropy in bits, from the frequencies of its characters;
the entropy of a set of samples is the mean over its samples. The target is the same measure on
the non-overlapping slices of held-out text of the sample length (`entropy_target`).

The search uses common random numbers: every evaluation draws from a new generator seeded with
the same seed, so the sampled entropy is a deterministic function of the temperature for that
seed. Bisection then needs the entropy to increase with the temperature on the bracket; when an
evaluation shows otherwise, the search reports it and returns the bracket instead of a point.
The curve of entropy (and, from its samples, of quality) over a grid of temperatures is always
produced as well (`entropy_curve`).
"""

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import torch
from torch import Tensor

from equipoise.inference.sampling import Generated, Sampler
from equipoise.runtime import make_generator


def unigram_entropy(sequences: Tensor, vocabulary: int) -> Tensor:
    """The unigram entropy in bits (N,), float64, of each sequence of `sequences` (N, L): -sum
    of p log2 p over the characters it contains, p the frequency in the sequence."""
    counts = torch.zeros(len(sequences), vocabulary, dtype=torch.float64)
    counts.scatter_add_(1, sequences.long(), torch.ones(sequences.shape, dtype=torch.float64))
    p = counts / sequences.shape[1]
    terms = torch.where(p > 0, -p * p.log2(), torch.zeros_like(p))
    return terms.sum(dim=1)


def mean_unigram_entropy(sequences: Tensor, vocabulary: int) -> float:
    """The mean over sequences of `unigram_entropy`."""
    return unigram_entropy(sequences, vocabulary).mean().item()


@dataclass(frozen=True)
class EntropyTarget:
    """The entropy of held-out text cut to the sample length."""

    mean: float
    lower_quartile: float
    upper_quartile: float
    slices: int


def entropy_target(tokens: Tensor, length: int, vocabulary: int) -> EntropyTarget:
    """The mean unigram entropy of the non-overlapping consecutive slices of `length`
    characters of the held-out `tokens` (T,), from its start, with the interquartile band of
    the slices' entropies. ValueError if no slice fits."""
    slices = len(tokens) // length
    if slices < 1:
        raise ValueError(f"{len(tokens)} characters hold no slice of {length}")
    entropies = unigram_entropy(tokens[: slices * length].view(slices, length), vocabulary)
    lower, upper = torch.quantile(entropies, torch.tensor([0.25, 0.75], dtype=torch.float64))
    return EntropyTarget(entropies.mean().item(), lower.item(), upper.item(), slices)


class SearchOutcome(StrEnum):
    FOUND = "found"
    """An evaluated temperature whose entropy lies within the tolerance of the target."""
    NOT_MONOTONE = "not_monotone"
    """The evaluated entropies do not increase with the temperature; the bracket is returned."""
    NOT_BRACKETED = "not_bracketed"
    """The target lies outside the entropies at the ends of the bracket."""
    NOT_CONVERGED = "not_converged"
    """The maximum number of iterations was reached; the last bracket is returned."""


@dataclass
class TemperatureSearch:
    outcome: SearchOutcome
    temperature: float | None
    """The temperature found; None unless the outcome is FOUND."""
    entropy: float | None
    bracket: tuple[float, float]
    """The bracket at the end of the search."""
    evaluations: list[tuple[float, float]] = field(default_factory=list)
    """Every (temperature, entropy) evaluated, in order."""


def monotone(evaluations: Sequence[tuple[float, float]]) -> bool:
    """Whether the entropies, ordered by temperature, never decrease."""
    ordered = sorted(evaluations)
    return all(a[1] <= b[1] for a, b in itertools.pairwise(ordered))


def bisect_temperature(
    entropy_at: Callable[[float], float],
    target: float,
    low: float,
    high: float,
    *,
    tolerance: float,
    max_iterations: int,
) -> TemperatureSearch:
    """Bisection on the temperature in [low, high] for |entropy_at(T) - target| ≤ `tolerance`,
    at most `max_iterations` evaluations inside the bracket. The ends are evaluated first; a
    decrease of the entropy with the temperature among the evaluated points stops the search
    (NOT_MONOTONE), as does a target outside the ends' entropies (NOT_BRACKETED)."""
    if not 0 < low < high:
        raise ValueError(f"the bracket needs 0 < low < high, not ({low}, {high})")
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("the tolerance and the number of iterations must be positive")
    evaluations = [(low, entropy_at(low)), (high, entropy_at(high))]

    def result(outcome, temperature=None, entropy=None) -> TemperatureSearch:
        return TemperatureSearch(outcome, temperature, entropy, (low, high), evaluations)

    if not monotone(evaluations):
        return result(SearchOutcome.NOT_MONOTONE)
    for temperature, entropy in evaluations:
        if abs(entropy - target) <= tolerance:
            return result(SearchOutcome.FOUND, temperature, entropy)
    if not evaluations[0][1] < target < evaluations[1][1]:
        return result(SearchOutcome.NOT_BRACKETED)
    for _ in range(max_iterations):
        middle = (low + high) / 2
        entropy = entropy_at(middle)
        evaluations.append((middle, entropy))
        if not monotone(evaluations):
            return result(SearchOutcome.NOT_MONOTONE)
        if abs(entropy - target) <= tolerance:
            return result(SearchOutcome.FOUND, middle, entropy)
        low, high = (middle, high) if entropy < target else (low, middle)
    return result(SearchOutcome.NOT_CONVERGED)


@dataclass(frozen=True)
class Request:
    """What a sampler is asked for at every temperature of a search or a curve."""

    prompt: Tensor
    count: int
    length: int
    knob: int
    seed: int
    """The seed of the generator of every evaluation (common random numbers)."""


def draw(sampler: Sampler, request: Request, temperature: float) -> Generated:
    """The samples at `temperature`, drawn from a new CPU generator seeded with `request.seed`:
    the generation only (`Sampler.generate`), since the curve and the search read only the
    sequences. Their own score draws after the generation from the same generator, so the
    sequences are those `Sampler.sample` would give; it is computed once where its FLOPs are
    reported (`generation_v11.c2_items`)."""
    generator = make_generator(request.seed)
    return sampler.generate(
        request.prompt, request.count, request.length, temperature, request.knob, generator
    )


def temperature_for_entropy(
    sampler: Sampler,
    target: float,
    request: Request,
    vocabulary: int,
    low: float,
    high: float,
    *,
    tolerance: float,
    max_iterations: int,
) -> TemperatureSearch:
    """`bisect_temperature` on the mean unigram entropy of the samples of `request`, every
    evaluation with the same seed."""

    def entropy_at(temperature: float) -> float:
        samples = draw(sampler, request, temperature)
        return mean_unigram_entropy(samples.sequences, vocabulary)

    return bisect_temperature(
        entropy_at, target, low, high, tolerance=tolerance, max_iterations=max_iterations
    )


@dataclass
class CurvePoint:
    temperature: float
    entropy: float
    samples: Generated
    """The samples, without their own score, from which the quality metrics are computed
    (method.md section 25.3)."""


def entropy_curve(
    sampler: Sampler, temperatures: Sequence[float], request: Request, vocabulary: int
) -> list[CurvePoint]:
    """The samples and their mean unigram entropy at every temperature of the grid, each with
    the same seed."""
    points = []
    for temperature in temperatures:
        samples = draw(sampler, request, temperature)
        entropy = mean_unigram_entropy(samples.sequences, vocabulary)
        points.append(CurvePoint(temperature, entropy, samples))
    return points


def grid_bracket(points: Sequence[CurvePoint], target: float) -> tuple[float, float] | None:
    """The two neighbouring temperatures of the grid, in increasing order, whose entropies on the
    curve `points` bracket `target` (the first such pair); None if no neighbouring pair does."""
    ordered = sorted(points, key=lambda point: point.temperature)
    for low, high in itertools.pairwise(ordered):
        if min(low.entropy, high.entropy) <= target <= max(low.entropy, high.entropy):
            return low.temperature, high.temperature
    return None


def temperature_on_curve(
    sampler: Sampler,
    target: float,
    request: Request,
    vocabulary: int,
    points: Sequence[CurvePoint],
    *,
    tolerance: float,
    max_iterations: int,
) -> TemperatureSearch:
    """The temperature whose entropy matches `target` by bisection between the neighbouring grid
    points of the entropy curve `points` that bracket it (design.md section 4.9, item 11:
    "bisection between grid points"), with the curve's seed (`temperature_for_entropy`). When no
    neighbouring pair brackets the target, NOT_BRACKETED, with the grid's ends as the bracket and
    the curve's points as the evaluations."""
    bracket = grid_bracket(points, target)
    if bracket is None:
        temperatures = sorted(point.temperature for point in points)
        evaluations = [(point.temperature, point.entropy) for point in points]
        return TemperatureSearch(
            SearchOutcome.NOT_BRACKETED, None, None, (temperatures[0], temperatures[-1]),
            evaluations,
        )  # fmt: skip
    return temperature_for_entropy(
        sampler, target, request, vocabulary, *bracket, tolerance=tolerance,
        max_iterations=max_iterations,
    )  # fmt: skip
