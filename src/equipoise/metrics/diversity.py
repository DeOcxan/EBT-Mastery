"""Diversity of samples (method.md section 26.6; design.md section 5, supplementary).

- distinct-n (Li et al. 2016, section 5.2: "the number of distinct unigrams and bigrams divided
  by total number of generated words"): the number of distinct n-grams of all samples over the
  total number of their tokens, characters or space-separated words;
- self-BLEU (Zhu et al. 2018, Texygen): the mean over samples of the BLEU of each sample against
  all the others as references, over words, with uniform weights over orders 1 to n and the
  smoothing Texygen uses, NLTK's `SmoothingFunction().method1` (a zero precision counts epsilon =
  0.1 matches over its denominator); clipped counts by the maximum over references, the brevity
  penalty against the closest reference length (the shorter one among ties), and BLEU 0 when no
  unigram matches, as NLTK's `sentence_bleu` computes them; n is an argument;
- duplication: the share of samples identical to another sample.
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

EPSILON = 0.1
"""NLTK's method1 epsilon, the default of `SmoothingFunction`."""


def ngrams(tokens: Sequence, n: int) -> list[tuple]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


class Unit(StrEnum):
    """The tokens of distinct-n."""

    CHARACTERS = "characters"
    WORDS = "words"
    """Space-separated words."""


@dataclass(frozen=True)
class Distinct:
    unit: Unit
    n: int
    value: float | None
    """None when the samples hold no token."""
    distinct: int
    """Distinct n-grams of all samples."""
    tokens: int
    """Tokens of all samples: the denominator (Li et al. 2016, section 5.2)."""


def distinct_n(samples: Sequence[str], n: int, unit: str) -> Distinct:
    """distinct-n of `samples` over "characters" or "words" (split on spaces): distinct n-grams
    over the total number of tokens."""
    unit = Unit(unit)
    every, tokens = set(), 0
    for sample in samples:
        units = list(sample) if unit is Unit.CHARACTERS else sample.split()
        tokens += len(units)
        every.update(ngrams(units, n))
    value = len(every) / tokens if tokens else None
    return Distinct(unit, n, value, len(every), tokens)


def bleu(hypothesis: Sequence[str], references: Sequence[Sequence[str]], n: int) -> float:
    """NLTK's sentence_bleu with uniform weights over orders 1 to n and method1 smoothing."""
    numerators, denominators = [], []
    for order in range(1, n + 1):
        counts = Counter(ngrams(hypothesis, order))
        most: Counter = Counter()
        for reference in references:
            for gram, count in Counter(ngrams(reference, order)).items():
                most[gram] = max(most[gram], count)
        numerators.append(sum(min(count, most[gram]) for gram, count in counts.items()))
        denominators.append(max(1, sum(counts.values())))
    if numerators[0] == 0:
        return 0.0
    precisions = [
        (EPSILON if numerator == 0 else numerator) / denominator
        for numerator, denominator in zip(numerators, denominators, strict=True)
    ]
    length = len(hypothesis)
    closest = min((len(r) for r in references), key=lambda r: (abs(r - length), r))
    penalty = 1.0 if length > closest else (0.0 if length == 0 else math.exp(1 - closest / length))
    return penalty * math.exp(math.fsum(math.log(p) / n for p in precisions))


@dataclass(frozen=True)
class SelfBleu:
    n: int
    smoothing: str
    value: float | None
    """None for fewer than two samples."""
    samples: int


def self_bleu(samples: Sequence[str], n: int) -> SelfBleu:
    """The mean over samples of the BLEU of each against all others, over words."""
    words = [sample.split() for sample in samples]
    smoothing = f"NLTK method1, epsilon {EPSILON}"
    if len(words) < 2:
        return SelfBleu(n, smoothing, None, len(words))
    scores = [bleu(words[i], words[:i] + words[i + 1 :], n) for i in range(len(words))]
    return SelfBleu(n, smoothing, math.fsum(scores) / len(scores), len(words))


@dataclass(frozen=True)
class Duplication:
    rate: float | None
    """None without samples."""
    duplicated: int
    samples: int


def duplication(samples: Sequence[str]) -> Duplication:
    """The share of samples identical to at least one other sample."""
    counts = Counter(samples)
    duplicated = sum(count for count in counts.values() if count > 1)
    rate = duplicated / len(samples) if samples else None
    return Duplication(rate, duplicated, len(samples))
