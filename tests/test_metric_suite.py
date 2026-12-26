"""Likelihood, divergences, compression ratio, calibration, diversity and selection on hand
inputs (method.md section 26)."""

import math
import random

import pytest
import torch

from equipoise.metrics.calibration import expected_calibration_error
from equipoise.metrics.compression import (
    bzip2_compressor,
    compression_ratio,
    gzip_compressor,
    xz_compressor,
)
from equipoise.metrics.divergence import (
    hashed_ngram_counts,
    jensen_shannon,
    ncd,
    ngram_divergence,
    word_unigram_counts,
)
from equipoise.metrics.diversity import bleu, distinct_n, duplication, self_bleu
from equipoise.metrics.likelihood import (
    Bpc,
    LikelihoodKind,
    bits_from_log_probabilities,
    block_bits,
    bpc_over_blocks,
)
from equipoise.metrics.selection import select, self_selection

# Likelihood


def test_the_bpc_over_blocks_is_the_sum_of_the_per_block_values_and_carries_its_kind():
    torch.manual_seed(0)
    log_probabilities = torch.randn(4, 16, 27).double().log_softmax(dim=-1)
    target = torch.randint(0, 27, (4, 16))
    each = [block_bits(log_probabilities[i : i + 1], target[i : i + 1]).item() for i in range(4)]
    assert block_bits(log_probabilities, target).tolist() == each
    bpc = bpc_over_blocks(log_probabilities, target, LikelihoodKind.EXACT, "exact")
    assert bpc.value == pytest.approx(math.fsum(each) / 64, abs=1e-14)
    assert (bpc.kind, bpc.blocks, bpc.characters) == (LikelihoodKind.EXACT, 4, 64)
    assert bpc.value == pytest.approx(
        bits_from_log_probabilities(log_probabilities, target), abs=1e-12
    )


def test_a_bpc_without_its_kind_is_refused():
    with pytest.raises(TypeError, match="kind"):
        Bpc(1.2, "exact", "exact", 1, 10)
    bound = bpc_over_blocks(
        torch.zeros(1, 2, 2).log_softmax(-1), torch.zeros(1, 2), LikelihoodKind.UPPER_BOUND, "≤"
    )
    assert (bound.kind, bound.label) == ("upper_bound", "≤")


# Jensen-Shannon divergence


def test_jensen_shannon_by_hand():
    assert jensen_shannon([1, 2, 3], [2, 4, 6]) == 0.0
    assert jensen_shannon([1, 0], [0, 1]) == 1.0
    # p = (1, 0), q = (1/2, 1/2): M = (3/4, 1/4).
    expected = (math.log2(4 / 3) + 0.5 * math.log2(2 / 3) + 0.5 * math.log2(2)) / 2
    assert jensen_shannon([1, 0], [1, 1]) == pytest.approx(expected, abs=1e-15)
    with pytest.raises(ValueError):
        jensen_shannon([1, 0], [0, 0])


def test_the_ngram_divergence_of_identical_and_of_disjoint_texts():
    rows = torch.tensor([[0, 1, 2, 0, 1], [2, 2, 1, 0, 0]])
    same = ngram_divergence(rows, rows.flip(0), 2, 5)
    assert (same.value, same.n, same.sample_ngrams) == (0.0, 2, 8)
    disjoint = ngram_divergence(torch.tensor([[0, 1, 0, 1]]), torch.tensor([[3, 4, 3]]), 2, 5)
    assert disjoint.value == 1.0 and disjoint.reference_ngrams == 2
    # n-grams never cross rows: two rows "01" and "23" hold 01 and 23, not 12.
    crossing = ngram_divergence(torch.tensor([[0, 1], [2, 3]]), torch.tensor([[0, 1, 2, 3]]), 2, 5)
    assert crossing.sample_ngrams == 2 and crossing.value > 0


def test_the_prefix_distributions():
    assert word_unigram_counts("the cat the dog") == {"the": 2, "cat": 1, "dog": 1}
    counts = hashed_ngram_counts("the cat sat", 3, 16)
    assert counts.sum() == len("the cat sat") - 2 and counts.shape == (16,)
    assert (hashed_ngram_counts("the cat sat", 3, 16) == counts).all()
    assert jensen_shannon(counts, counts) == 0.0


# Normalized compression distance


def english_like(characters: int, seed: int) -> bytes:
    """Random words of a 300-word vocabulary from a fixed generator, as ASCII."""
    rng = random.Random(seed)
    words = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 9)))
             for _ in range(300)]  # fmt: skip
    text = ""
    while len(text) < characters:
        text += rng.choice(words) + " "
    return text[:characters].encode()


COMPRESSORS = {
    "gzip": gzip_compressor(9),
    "bzip2": bzip2_compressor(9),
    "xz": xz_compressor(9, 2**26),
}


SELF_BOUND = {"gzip": 0.05, "bzip2": 0.3, "xz": 0.05}
"""The stated overhead of NCD(x, x) for 8 000 characters of random words. gzip encodes the
second copy of x as one length-distance pair per at most 258 bytes (DEFLATE's longest match), a
few bytes each, and xz as one long match: measured 0.030 and 0.013. bzip2 sorts the block
(Burrows-Wheeler) and pays for the repeat far more: measured 0.26 (0.23 at 2 000 characters, 0.32
at 30 000), so its bound is 0.3. Its NCD of two independent texts exceeds 1 (1.03 here), the
non-normal behaviour Cebrian, Alfonseca & Ortega (2005) describe."""


@pytest.mark.parametrize("name", COMPRESSORS)
def test_the_ncd_of_a_text_with_itself_is_near_0_and_with_another_text_is_not(name):
    compressor = COMPRESSORS[name]
    x, y = english_like(8000, 1), english_like(8000, 2)
    assert ncd(x, x, compressor).value < SELF_BOUND[name]
    result = ncd(x, y, compressor)
    assert result.value > 0.8
    assert result.value == (
        result.compressed_xy - min(result.compressed_x, result.compressed_y)
    ) / max(result.compressed_x, result.compressed_y)


def test_the_ncd_raises_when_xy_does_not_fit_the_window():
    """gzip's matches reach 32 768 - 262 = 32 506 bytes back (zlib's MAX_DIST): x and y of
    20 000 bytes each do not fit."""
    x = english_like(20_000, 1)
    with pytest.raises(ValueError, match="window"):
        ncd(x, x, gzip_compressor(9))
    assert gzip_compressor(9).window == 32_506 and bzip2_compressor(9).window == 900_000
    assert ncd(x, x, xz_compressor(9, 2**26)).value < 0.05


# Compression ratio


def test_the_compression_ratio_of_samples_against_validation_slices():
    samples = ["abab" * 100, "abab" * 100]
    slices = [english_like(400, 1).decode(), english_like(400, 2).decode()]
    gzip = gzip_compressor(9)
    result = compression_ratio(samples, slices, gzip)
    joined_samples = "\n".join(samples).encode()
    assert result.sample_ratio == len(joined_samples) / gzip.size(joined_samples)
    assert result.ratio == result.sample_ratio / result.reference_ratio > 1
    assert compression_ratio(slices, slices, xz_compressor(9, 2**20)).ratio == 1.0
    with pytest.raises(ValueError, match="32768"):
        compression_ratio(["a" * 32_769], ["b"], gzip)
    with pytest.raises(ValueError, match="equally many"):
        compression_ratio(samples, slices[:1], gzip)


# Calibration


def test_perfectly_calibrated_probabilities_give_an_ece_near_0():
    """200 000 positions, two classes, confidence c uniform in [0.5, 1] and the top class
    correct with probability c. Each of the 10 bins holds about 20 000 positions, so its
    accuracy has a standard deviation of at most sqrt(0.25 / 20 000) = 0.0035; the ECE, a
    weighted mean of absolute deviations, stays below 0.01."""
    generator = torch.Generator().manual_seed(0)
    n = 200_000
    c = 0.5 + 0.5 * torch.rand(n, generator=generator, dtype=torch.float64)
    probabilities = torch.stack((c, 1 - c), dim=1)
    correct = torch.rand(n, generator=generator, dtype=torch.float64) < c
    target = torch.where(correct, 0, 1)
    result = expected_calibration_error(probabilities, target, 10)
    assert result.ece < 0.01 and sum(result.counts) == n
    assert result.counts[:5] == (0, 0, 0, 0, 0)  # confidences above 0.5 only


def test_a_constant_over_confident_predictor_has_its_known_gap():
    """Confidence 0.9 on every position, correct on 6 of 10: ECE = |0.6 - 0.9| = 0.3."""
    probabilities = torch.tensor([[0.9, 0.1]] * 10, dtype=torch.float64)
    target = torch.tensor([0] * 6 + [1] * 4)
    result = expected_calibration_error(probabilities, target, 10)
    assert result.ece == pytest.approx(0.3, abs=1e-15)
    assert result.counts[8] == 10 and result.accuracy[8] == 0.6
    assert result.accuracy[0] is None and result.confidence[8] == pytest.approx(0.9)


# Diversity


def test_distinct_n_over_characters_and_words():
    """Distinct n-grams over the total number of tokens (Li et al. 2016, section 5.2)."""
    chars = distinct_n(["abab", "abc"], 2, "characters")  # ab, ba, bc distinct; 7 characters
    assert (chars.distinct, chars.tokens, chars.value) == (3, 7, 3 / 7)
    words = distinct_n(["the cat", "the cat sat"], 1, "words")  # the, cat, sat; 5 words
    assert (words.distinct, words.tokens, words.value) == (3, 5, 0.6)
    bigrams = distinct_n(["the cat", "the cat sat"], 2, "words")  # "the cat", "cat sat"
    assert (bigrams.distinct, bigrams.value) == (2, 0.4)
    assert distinct_n([""], 1, "characters").value is None


def test_bleu_and_self_bleu_by_hand():
    """Hypothesis "a b c d" against "a b c e": unigram precision 3/4, bigram 2/3, equal lengths,
    so BLEU-2 = sqrt(3/4 · 2/3) = sqrt(1/2). BLEU-4: trigram 1/2, four-gram 0 smoothed to 0.1/1
    (method1), so (3/4 · 2/3 · 1/2 · 0.1)^(1/4)."""
    hypothesis, reference = ["a", "b", "c", "d"], ["a", "b", "c", "e"]
    assert bleu(hypothesis, [reference], 2) == pytest.approx(math.sqrt(0.5), abs=1e-15)
    assert bleu(hypothesis, [reference], 4) == pytest.approx((0.75 * 2 / 3 * 0.5 * 0.1) ** 0.25)
    assert bleu(["x", "y"], [reference], 2) == 0.0
    # Brevity: "a b" against "a b c e": exp(1 - 4/2).
    assert bleu(["a", "b"], [reference], 1) == pytest.approx(math.exp(-1))
    pair = self_bleu(["a b c d", "a b c e"], 2)
    assert pair.value == pytest.approx(math.sqrt(0.5)) and pair.smoothing.startswith("NLTK")
    assert self_bleu(["a b", "a b", "a b"], 2).value == 1.0
    assert self_bleu(["only one"], 2).value is None


def test_the_duplication_rate():
    assert duplication(["a", "a", "b"]).rate == pytest.approx(2 / 3)
    assert duplication(["a", "b"]).rate == 0.0 and duplication([]).rate is None


# Selection (C3)


def test_selection_by_the_own_cost_against_random_and_oracle_by_hand():
    errors = torch.tensor([[3.0, 1.0, 2.0], [1.0, 5.0, 3.0]])
    costs = torch.tensor([[0.0, 1.0, 2.0], [2.0, 2.0, 0.0]])
    result = select(errors, costs)
    # chosen: 3 and 3; random: 2 and 3; oracle: 1 and 1.
    assert (result.chosen, result.random, result.oracle) == (3.0, 2.5, 1.0)
    assert result.fraction == pytest.approx((2.5 - 3.0) / 1.5)
    with pytest.raises(ValueError, match="finite"):
        select(errors, torch.full((2, 3), float("nan")))


def test_the_judge_measures_and_only_the_own_cost_chooses():
    candidates = torch.tensor([[[0.0], [1.0], [2.0]]])
    costs = torch.tensor([[2.0, 0.0, 1.0]])
    first = self_selection(candidates, costs, lambda c: c.squeeze(-1))
    second = self_selection(candidates, costs, lambda c: -c.squeeze(-1))
    assert (first.chosen, second.chosen) == (1.0, -1.0)  # candidate 1 both times


def test_calibration_counts_on_the_cpu_whatever_the_device_of_its_inputs(monkeypatch):
    """The weighted `bincount` runs on the CPU (it throws on CUDA under deterministic
    algorithms): the inputs are moved to the CPU first. Checked by refusing any weighted
    bincount on another device."""
    original = torch.bincount

    def cpu_only(index, weights=None, minlength=0):
        assert index.device.type == "cpu" and (weights is None or weights.device.type == "cpu")
        return original(index, weights=weights, minlength=minlength)

    monkeypatch.setattr(torch, "bincount", cpu_only)
    probabilities = torch.tensor([[0.9, 0.1], [0.4, 0.6]], dtype=torch.float32)
    found = expected_calibration_error(probabilities, torch.tensor([0, 0]), 15)
    assert found.bins == 15 and found.counts[13] == 1 and found.counts[9] == 1


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("mps", marks=[pytest.mark.mps, pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="MPS backend not available")]),
        pytest.param("cuda", marks=[pytest.mark.cuda, pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA backend not available")]),
    ],
)  # fmt: skip
def test_calibration_of_accelerator_tensors_equals_that_on_the_cpu(device):
    """Inputs on MPS (no float64) or CUDA (weighted bincount throws under deterministic
    algorithms) give the CPU's result: the counts are made on the CPU."""
    probabilities = torch.tensor([[0.9, 0.1], [0.4, 0.6], [0.7, 0.3]])
    target = torch.tensor([0, 0, 1])
    expected = expected_calibration_error(probabilities, target, 15)
    assert expected_calibration_error(probabilities.to(device), target.to(device), 15) == expected
