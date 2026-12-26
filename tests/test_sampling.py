"""Sampling, entropy matching and best-of-N (method.md sections 25.2 to 25.5)."""

import math

import pytest
import torch

from equipoise.config import TextTransformerConfig
from equipoise.inference.best_of_n import choose
from equipoise.inference.sampling import (
    AutoregressiveSampler,
    Generated,
    categorical_draw,
    sequence_cost,
)
from equipoise.inference.temperature import (
    Request,
    SearchOutcome,
    bisect_temperature,
    entropy_curve,
    entropy_target,
    mean_unigram_entropy,
    temperature_for_entropy,
    unigram_entropy,
)
from equipoise.models.text_transformer import CausalTransformer
from equipoise.runtime import make_generator


def small_transformer(seed: int = 0) -> CausalTransformer:
    torch.manual_seed(seed)
    return CausalTransformer(TextTransformerConfig(9, 16, 2, "split", head_width=8)).eval()


# The draw


def test_the_float64_draw_matches_known_probabilities():
    p = torch.tensor([0.1, 0.2, 0.7], dtype=torch.float64)
    logits = p.log().float().expand(200_000, 3)
    drawn = categorical_draw(logits, 1.0, make_generator(3)).flatten()
    frequencies = torch.bincount(drawn, minlength=3).double() / len(drawn)
    # Three binomial standard deviations of a frequency near 0.5 over 200 000 draws: 0.0034.
    assert torch.allclose(frequencies, p, atol=0.0034)


def test_the_draw_is_the_float64_softmax_at_the_temperature_on_the_cpu():
    logits = torch.randn(5, 7)
    for temperature in (0.5, 1.0, 2.0):
        expected = torch.multinomial(
            (logits.double() / temperature).softmax(dim=-1), 1, generator=make_generator(1)
        )
        drawn = categorical_draw(logits, temperature, make_generator(1))
        assert torch.equal(drawn, expected)
        assert drawn.dtype == torch.int64 and drawn.device.type == "cpu"


V1_0_DRAWS = [0, 1, 3, 1, 3, 3, 2, 0, 3, 2, 0, 3]
"""Recorded once from the draw of the v1.0 `text_lm.generate`, verbatim from its v1.0 source
(`probabilities = logits.cpu().double().softmax(dim=-1)`, `torch.multinomial(probabilities, 1,
generator=generator)`), on the logits below with a generator seeded 7. The generated v1.0 texts
themselves are checked by the reference test (text/lm/fast/*: artifacts/samples/texts)."""


def test_at_temperature_1_the_draw_gives_the_recorded_v1_0_draws():
    logits = torch.tensor(
        [[0.3, -1.2, 2.0, 0.0, 0.5], [1.0, 1.0, -0.5, 0.2, -2.0], [-0.1, 0.4, 0.4, 1.5, 0.0]] * 4
    )
    drawn = categorical_draw(logits, 1.0, make_generator(7))
    assert drawn.flatten().tolist() == V1_0_DRAWS


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan")])
def test_a_temperature_that_is_not_positive_raises(temperature):
    with pytest.raises(ValueError, match="positive"):
        categorical_draw(torch.zeros(1, 2), temperature, make_generator(0))


# Best-of-N


def test_best_of_n_picks_the_lowest_cost_and_the_first_among_ties():
    costs = torch.tensor([[3.0, 1.0, 2.0], [2.0, 0.5, 0.5], [4.0, 4.0, 4.0]])
    assert choose(costs).tolist() == [1, 1, 0]
    with pytest.raises(ValueError, match="finite"):
        choose(torch.tensor([[0.0, float("nan")]]))


def test_a_sequence_cost_is_the_mean_of_its_scores_over_the_positions():
    """Design.md section 4.9, item 13: the one rule of best-of-N by the own score."""
    scores = torch.tensor([[1.0, 2.0, 6.0], [3.0, 3.0, 3.0]], dtype=torch.float64)
    assert sequence_cost(scores).tolist() == [3.0, 3.0]
    assert sequence_cost(scores.view(1, 2, 3)).shape == (1, 2)


def test_candidates_of_equal_length_choose_the_same_index_under_the_sum_and_the_mean():
    """Why the mean of item 13 changes no output: every candidate a sampler compares has the same
    length, and the mean is the sum divided by that length."""
    generator = make_generator(3)
    for length in (1, 5, 8, 64):
        scores = torch.rand(50, 7, length, dtype=torch.float64, generator=generator) * 4
        assert torch.equal(choose(sequence_cost(scores)), choose(scores.sum(dim=-1)))


def test_best_of_n_returns_the_drawn_candidate_with_the_lowest_mean_negative_log_likelihood():
    model, prompt = small_transformer(), torch.tensor([1, 2, 3])
    sampler = AutoregressiveSampler(model, context=16)
    chosen = sampler.sample(prompt, 3, 6, 1.0, 4, make_generator(5))
    # The same draws one candidate per row: the 12 candidates, 4 per returned sequence.
    every = sampler.sample(prompt, 12, 6, 1.0, 1, make_generator(5))
    costs = every.scores.view(3, 4, 6).mean(dim=-1)
    index = torch.arange(3) * 4 + costs.argmin(dim=1)
    assert torch.equal(chosen.sequences, every.sequences[index])
    assert torch.equal(chosen.scores, every.scores[index])


def test_an_evaluating_model_never_chooses():
    """Design.md section 4.9, item 13: the sampler chooses by its own mean negative
    log-likelihood.
    Another model's likelihood of the same candidates would choose differently in at least one group
    here, and the sampler still returns the candidate of its own choice."""
    model, prompt = small_transformer(), torch.tensor([4, 5])
    sampler = AutoregressiveSampler(model, context=16)
    chosen = sampler.sample(prompt, 6, 5, 1.5, 3, make_generator(9))
    every = sampler.sample(prompt, 18, 5, 1.5, 1, make_generator(9))
    own = every.scores.mean(dim=1).view(6, 3)
    evaluator = small_transformer(10)
    full = torch.cat((prompt.repeat(18, 1), every.sequences), dim=1)
    with torch.no_grad():
        log_p = evaluator(full[:, :-1]).double().log_softmax(dim=-1)[:, len(prompt) - 1 :]
    other = -log_p.gather(-1, every.sequences.unsqueeze(-1)).squeeze(-1).mean(dim=1).view(6, 3)
    own_choice, other_choice = own.argmin(dim=1), other.argmin(dim=1)
    assert (own_choice != other_choice).any()
    expected = every.sequences.view(6, 3, 5)[torch.arange(6), own_choice]
    assert torch.equal(chosen.sequences, expected)


# Entropy


def test_the_unigram_entropy_of_a_hand_sample():
    # "aab" and "abc" over the alphabet {a, b, c}: H = -(2/3) log2(2/3) - (1/3) log2(1/3), log2 3.
    sequences = torch.tensor([[0, 0, 1], [0, 1, 2]])
    expected = [-(2 / 3) * math.log2(2 / 3) - (1 / 3) * math.log2(1 / 3), math.log2(3)]
    assert unigram_entropy(sequences, 3).tolist() == pytest.approx(expected, abs=1e-15)
    assert mean_unigram_entropy(sequences, 3) == pytest.approx(sum(expected) / 2, abs=1e-15)


def test_the_entropy_target_of_hand_slices():
    # Slices of 2: "ab" (1 bit), "aa" (0), "cd" (1), "dd" (0); the last character is left out.
    tokens = torch.tensor([0, 1, 0, 0, 2, 3, 3, 3, 1])
    target = entropy_target(tokens, 2, 4)
    assert (target.mean, target.slices) == (0.5, 4)
    assert (target.lower_quartile, target.upper_quartile) == (0.0, 1.0)
    with pytest.raises(ValueError, match="no slice"):
        entropy_target(tokens, 10, 4)


def two_class_entropy(temperature: float) -> float:
    """The entropy in bits of softmax((0, 1) / T): the binary entropy of sigmoid(1 / T)."""
    p = 1 / (1 + math.exp(-1 / temperature))
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def test_the_temperature_solver_on_a_two_class_distribution():
    target = two_class_entropy(2.0)
    search = bisect_temperature(
        two_class_entropy, target, 0.1, 10.0, tolerance=1e-12, max_iterations=100
    )
    assert search.outcome is SearchOutcome.FOUND
    assert search.temperature == pytest.approx(2.0, rel=1e-6)
    assert abs(search.entropy - target) <= 1e-12


def test_a_target_outside_the_bracket_and_too_few_iterations_are_reported():
    outside = bisect_temperature(
        two_class_entropy, 0.999, 0.1, 1.0, tolerance=1e-9, max_iterations=50
    )
    assert outside.outcome is SearchOutcome.NOT_BRACKETED and outside.temperature is None
    short = bisect_temperature(
        two_class_entropy, two_class_entropy(2.0), 0.1, 10.0, tolerance=1e-12, max_iterations=3
    )
    assert short.outcome is SearchOutcome.NOT_CONVERGED and short.temperature is None
    assert len(short.evaluations) == 5


def test_a_non_monotone_entropy_is_reported_with_the_bracket():
    """An entropy that falls between 1 and 2 although it rises from 1 to 4."""
    values = {1.0: 1.0, 4.0: 3.0, 2.5: 0.5}
    search = bisect_temperature(
        values.__getitem__, 2.0, 1.0, 4.0, tolerance=1e-6, max_iterations=10
    )
    assert search.outcome is SearchOutcome.NOT_MONOTONE
    assert search.temperature is None and search.bracket == (1.0, 4.0)
    assert search.evaluations == [(1.0, 1.0), (4.0, 3.0), (2.5, 0.5)]


class FixedEntropySampler:
    """A sampler whose samples have the unigram entropy given for each temperature."""

    def __init__(self, entropy_by_temperature: dict[float, int]):
        self.distinct = entropy_by_temperature

    def generate(self, prompt, count, length, temperature, knob, generator) -> Generated:
        # `distinct` characters used equally often: entropy log2(distinct).
        row = torch.arange(length) % self.distinct[temperature]
        return Generated(row.repeat(count, 1), None, 0, 0)


def test_temperature_for_entropy_reports_a_sampled_entropy_that_is_not_monotone():
    sampler = FixedEntropySampler({0.5: 2, 2.0: 8, 1.25: 1})
    request = Request(torch.tensor([0]), count=2, length=8, knob=1, seed=0)
    search = temperature_for_entropy(
        sampler, 2.0, request, 8, 0.5, 2.0, tolerance=1e-9, max_iterations=5
    )
    assert search.outcome is SearchOutcome.NOT_MONOTONE
    assert search.bracket == (0.5, 2.0)


def test_with_common_random_numbers_the_entropy_rises_with_the_temperature_on_a_fixed_model():
    model = small_transformer()
    sampler = AutoregressiveSampler(model, context=40)
    request = Request(torch.tensor([1, 2, 3]), count=64, length=30, knob=1, seed=11)
    curve = entropy_curve(sampler, [0.25, 0.5, 1.0, 2.0, 4.0], request, 9)
    entropies = [point.entropy for point in curve]
    assert entropies == sorted(entropies) and entropies[0] < entropies[-1]
    again = entropy_curve(sampler, [1.0], request, 9)[0]
    assert torch.equal(again.samples.sequences, curve[2].samples.sequences)


def test_temperature_for_entropy_finds_the_temperature_of_a_sampled_target():
    model = small_transformer()
    sampler = AutoregressiveSampler(model, context=40)
    request = Request(torch.tensor([1, 2, 3]), count=32, length=30, knob=1, seed=4)
    target = entropy_curve(sampler, [1.0], request, 9)[0].entropy
    search = temperature_for_entropy(
        sampler, target, request, 9, 0.5, 1.5, tolerance=1e-9, max_iterations=1
    )
    assert search.outcome is SearchOutcome.FOUND and search.temperature == 1.0
