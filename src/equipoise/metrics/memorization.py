"""Memorization (method.md section 26.8; design.md section 5, supplementary).

The share of the generated spans of SPAN = 20 characters that occur in the training data, against
the same share for held-out text: every window of 20 consecutive characters of a sample counts,
overlapping ones included, so a copied span of 20 + k characters counts k + 1 windows.

The index is a sorted array of the 64-bit hashes of every 20-character window of the training
text, with each window's start (uint32 below 2^32 characters): the hash of x_1 ... x_20 is
sum_j x_j · BASE^(20-j) modulo 2^64.
A hash hit is confirmed by comparing the characters at every stored start with that hash, so a
collision never counts as a copy.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from torch import Tensor

SPAN = 20
BASE = 1_000_003
"""The odd base of the polynomial hash."""


def polynomial_hash(windows: np.ndarray) -> np.ndarray:
    """The hash (uint64) of each row of `windows` (m, span): sum_j x_j · BASE^(span-j) modulo
    2^64."""
    hashes = np.zeros(len(windows), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for column in range(windows.shape[1]):
            hashes = hashes * np.uint64(BASE) + windows[:, column].astype(np.uint64)
    return hashes


Hasher = Callable[[np.ndarray], np.ndarray]


@dataclass
class SpanIndex:
    """The sorted hashes of every `span`-character window of the training text, the start of
    each, the text to confirm hits, and the hash function."""

    text: np.ndarray
    hashes: np.ndarray
    starts: np.ndarray
    span: int
    hasher: Hasher

    @property
    def nbytes(self) -> int:
        return self.text.nbytes + self.hashes.nbytes + self.starts.nbytes

    def contains(self, windows: np.ndarray) -> np.ndarray:
        """Whether each row of `windows` (m, span) occurs in the text (bool, m): every stored
        window with the same hash is compared character by character."""
        hashes = self.hasher(windows)
        low = np.searchsorted(self.hashes, hashes, side="left")
        high = np.searchsorted(self.hashes, hashes, side="right")
        found = np.zeros(len(windows), dtype=bool)
        offsets = np.arange(self.span)
        for row in np.nonzero(high > low)[0]:
            starts = self.starts[low[row] : high[row]].astype(np.int64)
            candidates = self.text[starts[:, None] + offsets]
            found[row] = bool((candidates == windows[row]).all(axis=1).any())
        return found


def build_index(text: np.ndarray, span: int = SPAN, hasher: Hasher = polynomial_hash) -> SpanIndex:
    """The index of every `span`-character window of the training characters `text`."""
    text = np.asarray(text, dtype=np.uint8)
    if len(text) < span:
        raise ValueError(f"a text of {len(text)} characters holds no {span}-character window")
    hashes = hasher(np.lib.stride_tricks.sliding_window_view(text, span))
    order = np.argsort(hashes, kind="stable")
    starts = order.astype(np.uint32 if len(text) < 2**32 else np.uint64)
    return SpanIndex(text, hashes[order], starts, span, hasher)


def windows_of(rows: Tensor, span: int) -> np.ndarray:
    """Every `span`-character window within each row of `rows` (R, L), as (m, span) uint8."""
    rows = rows.cpu().numpy().astype(np.uint8)
    if rows.shape[1] < span:
        return np.zeros((0, span), dtype=np.uint8)
    view = np.lib.stride_tricks.sliding_window_view(rows, span, axis=1)
    return view.reshape(-1, span)


@dataclass(frozen=True)
class Memorization:
    span: int
    sample_share: float | None
    """Share of the samples' windows found in the training text; None without windows."""
    reference_share: float | None
    """The same share for held-out text."""
    sample_windows: int
    sample_found: int
    reference_windows: int
    reference_found: int


def memorization(samples: Tensor, reference: Tensor, index: SpanIndex) -> Memorization:
    """The share of the `index.span`-character windows of `samples` (N, L) and of held-out
    `reference` rows (R, L') that occur in the training text."""
    sample_windows = windows_of(samples, index.span)
    reference_windows = windows_of(reference, index.span)
    found = int(index.contains(sample_windows).sum())
    reference_found = int(index.contains(reference_windows).sum())

    def share(hits: int, total: int) -> float | None:
        return hits / total if total else None

    return Memorization(
        index.span,
        share(found, len(sample_windows)),
        share(reference_found, len(reference_windows)),
        len(sample_windows),
        found,
        len(reference_windows),
        reference_found,
    )
