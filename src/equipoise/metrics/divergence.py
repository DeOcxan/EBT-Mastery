"""Sample-quality divergences, the primary measure of C2 (method.md section 26.3; design.md
section 5, Generation quality), and the distributions of the prefix-representativeness
measurement (design.md section 4.9, item 28).

- Character n-gram divergence: the Jensen-Shannon divergence in bits (base 2, so it lies in
  [0, 1]) between the n-gram frequencies of the samples and those of held-out text; n is open
  (item 8) and an argument. n-grams are counted within each row, never across rows.
- Compression-based divergence: the normalized compression distance of Cilibrasi & Vitanyi
  (2005), NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y)), with C a compressor
  (`metrics/compression.py`). A real compressor finds repetitions only within its window, so
  C(xx) ≈ C(x) fails for longer strings and NCD stops measuring similarity (Cebrian, Alfonseca &
  Ortega 2005): `ncd` raises unless the compressor's window exceeds len(x) + len(y). How samples
  and held-out text form x and y is fixed with item 8.
- Prefix representativeness: word-unigram and hashed character n-gram distributions, compared by
  the same Jensen-Shannon divergence; the measurement itself is a tool.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from torch import Tensor

from equipoise.metrics.compression import Compressor
from equipoise.metrics.ngram import codes


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """The Jensen-Shannon divergence in bits of two distributions on the same support (counts or
    probabilities; each is normalized): (KL(P || M) + KL(Q || M)) / 2 with M = (P + Q) / 2."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape or p.sum() <= 0 or q.sum() <= 0 or (p < 0).any() or (q < 0).any():
        raise ValueError("two non-negative, non-zero distributions on the same support")
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a: np.ndarray) -> float:
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / m[mask])).sum())

    return (kl(p) + kl(q)) / 2


def aligned(first: dict, second: dict) -> tuple[np.ndarray, np.ndarray]:
    """The counts of two count tables over the union of their keys, in one order."""
    keys = sorted(set(first) | set(second))
    return (
        np.array([first.get(key, 0) for key in keys], dtype=np.float64),
        np.array([second.get(key, 0) for key in keys], dtype=np.float64),
    )


def ngram_counts(rows: Tensor, n: int, vocabulary: int) -> dict[int, int]:
    """The counts of the integer-coded character n-grams within each row of `rows` (R, L)
    (`ngram.codes`)."""
    tokens = rows.cpu().numpy().astype(np.int64)
    if tokens.shape[1] < n:
        raise ValueError(f"rows of {tokens.shape[1]} characters hold no {n}-gram")
    keys, counts = np.unique(codes(tokens, n, vocabulary), return_counts=True)
    return dict(zip(keys.tolist(), counts.tolist(), strict=True))


@dataclass(frozen=True)
class NgramDivergence:
    n: int
    value: float
    """Jensen-Shannon divergence in bits, in [0, 1]."""
    sample_ngrams: int
    reference_ngrams: int


def ngram_divergence(
    samples: Tensor, reference: Tensor, n: int, vocabulary: int
) -> NgramDivergence:
    """The Jensen-Shannon divergence between the character n-gram frequencies of `samples`
    (N, L) and of held-out `reference` rows (R, L')."""
    first, second = ngram_counts(samples, n, vocabulary), ngram_counts(reference, n, vocabulary)
    p, q = aligned(first, second)
    return NgramDivergence(n, jensen_shannon(p, q), int(p.sum()), int(q.sum()))


@dataclass(frozen=True)
class Ncd:
    compressor: str
    level: int
    value: float
    compressed_x: int
    compressed_y: int
    compressed_xy: int


def ncd(x: bytes, y: bytes, compressor: Compressor) -> Ncd:
    """NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y)). ValueError unless the
    compressor's window exceeds len(x) + len(y)."""
    if compressor.window <= len(x) + len(y):
        raise ValueError(
            f"{compressor.name}'s window of {compressor.window} bytes does not exceed "
            f"len(xy) = {len(x) + len(y)}: NCD would not measure similarity"
        )
    cx, cy, cxy = compressor.size(x), compressor.size(y), compressor.size(x + y)
    value = (cxy - min(cx, cy)) / max(cx, cy)
    return Ncd(compressor.name, compressor.level, value, cx, cy, cxy)


def word_unigram_counts(text: str) -> Counter:
    """The counts of the space-separated words of `text`."""
    return Counter(text.split())


FIBONACCI_MULTIPLIER = 0x9E3779B97F4A7C15
"""2^64 / golden ratio, odd: the multiplier of Fibonacci hashing (Knuth)."""


def hashed_ngram_counts(text: str, n: int, buckets: int) -> np.ndarray:
    """The counts (buckets,) of the character n-grams of `text` hashed into `buckets` buckets:
    each n-gram's bytes form an integer, multiplied by FIBONACCI_MULTIPLIER modulo 2^64; the
    upper 32 bits of the product modulo `buckets` are the bucket. Requires single-byte characters
    and n ≤ 8."""
    data = np.frombuffer(text.encode("ascii"), dtype=np.uint8).astype(np.uint64)
    if not 1 <= n <= 8 or len(data) < n:
        raise ValueError("1 ≤ n ≤ 8 and a text of at least n characters")
    count = len(data) - n + 1
    code = np.zeros(count, dtype=np.uint64)
    for offset in range(n):
        code = (code << np.uint64(8)) | data[offset : offset + count]
    with np.errstate(over="ignore"):
        hashed = code * np.uint64(FIBONACCI_MULTIPLIER)
    upper = hashed >> np.uint64(32)
    return np.bincount((upper % np.uint64(buckets)).astype(np.int64), minlength=buckets)
