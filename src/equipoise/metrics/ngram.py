"""Character n-gram model with interpolated Kneser-Ney smoothing: the floor of design.md section
4.6 (method.md section 26.2).

The form implemented is Chen & Goodman (1999), Section 2.7, Equation (13):

    p_KN(w_i | w_{i-n+1}^{i-1}) = max{c(w_{i-n+1}^i) - D, 0} / sum_{w_i} c(w_{i-n+1}^i)
        + D / sum_{w_i} c(w_{i-n+1}^i) · N_1+(w_{i-n+1}^{i-1} •) · p_KN(w_i | w_{i-n+2}^{i-1})

with, at every lower order, the count c replaced by the continuation count of Equation (14),
N_1+(• w_{i-n+2}^i) = |{w_{i-n+1} : c(w_{i-n+1}^i) > 0}|, the number of distinct characters seen
before the shorter n-gram. Each order k has its own discount from Equation (11),
D_k = n_1 / (n_1 + 2 n_2), with n_1 and n_2 the numbers of k-grams whose count at that order is 1
and 2. At an order with no singletons (n_1 = 0), D_k = 0 (decided 26 November 2026): the
estimate reserves unseen mass in proportion to singletons, and with none it reserves none, the
limit of the formula as n_1 -> 0 (it already gives 0 when n_1 = 0 and n_2 > 0, and is undefined
only when n_2 = 0 as well). With 27 symbols this happens at the unigram level, where every
character has three or more distinct predecessors. The recursion ends, as in Section 2.3, at the
zeroth-order uniform distribution 1 / |V|, into which the unigram level is interpolated by the
same equation; where the unigram discount is 0 the uniform floor gets weight 0, and a symbol
never seen in the training text then has probability 0. D = 0 can also happen at a higher order
whose counts have no singletons: there a character never seen after a seen context gets
probability 0, its BPC is infinite, and `choose_order` then passes over that order (its BPC is
never the lowest). A context never seen at order k (sum
of counts 0) takes the order k - 1 distribution unchanged. A position with fewer than k - 1
earlier characters uses the longest context it has.

Counts are stored as sorted int64 arrays of integer-coded k-grams (the code of x_1 ... x_k is
sum_j x_j · V^(k-j)) with int64 counts, and for every context its count total and its number of
distinct continuations: the memory is known from the number of distinct k-grams
(`NgramModel.nbytes`).
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


def codes(tokens: np.ndarray, length: int, vocabulary: int) -> np.ndarray:
    """The integer code (int64) of every k-gram, k = `length`, along the last axis of `tokens`
    (one row or several), in text order: sum_j x_j · V^(k-j). ValueError when V^k does not fit in
    a signed 64-bit integer, where codes would overflow."""
    if vocabulary**length >= 2**63:
        raise ValueError(f"{vocabulary}^{length} n-gram codes do not fit in 64 bits")
    tokens = np.asarray(tokens, dtype=np.int64)
    count = tokens.shape[-1] - length + 1
    if count < 1:
        return np.zeros((*tokens.shape[:-1], 0), dtype=np.int64)
    code = np.zeros((*tokens.shape[:-1], count), dtype=np.int64)
    for offset in range(length):
        code = code * vocabulary + tokens[..., offset : offset + count]
    return code


@dataclass
class Level:
    """The counts of one order k: its k-grams with their counts (raw at the highest order,
    continuation counts below), and its contexts (k - 1-grams) with their count totals and
    their numbers of distinct continuations."""

    order: int
    keys: np.ndarray
    counts: np.ndarray
    contexts: np.ndarray
    totals: np.ndarray
    distinct: np.ndarray
    discount: float
    singletons: bool
    """Whether the order has singletons (n_1 > 0), so that D comes from Equation (11); False
    where the rule D = 0 applies."""

    @property
    def nbytes(self) -> int:
        arrays = (self.keys, self.counts, self.contexts, self.totals, self.distinct)
        return sum(array.nbytes for array in arrays)


def discount(counts: np.ndarray) -> float:
    """D = n_1 / (n_1 + 2 n_2), Chen & Goodman (1999) Equation (11), with D = 0 where n_1 = 0
    (the decided rule; the module docstring)."""
    n1, n2 = int((counts == 1).sum()), int((counts == 2).sum())
    return n1 / (n1 + 2 * n2) if n1 > 0 else 0.0


def level(keys: np.ndarray, counts: np.ndarray, order: int, vocabulary: int) -> Level:
    """A level from its sorted k-gram keys and their counts."""
    prefixes = keys // vocabulary
    contexts, starts, distinct = np.unique(prefixes, return_index=True, return_counts=True)
    totals = np.add.reduceat(counts, starts)
    singletons = bool((counts == 1).any())
    return Level(order, keys, counts, contexts, totals, distinct, discount(counts), singletons)


@dataclass
class NgramModel:
    """An interpolated Kneser-Ney model of order `order` over `vocabulary` symbols; `levels[k-1]`
    holds order k."""

    order: int
    vocabulary: int
    levels: list[Level]

    @property
    def nbytes(self) -> int:
        return sum(level.nbytes for level in self.levels)

    def probabilities(self, histories: np.ndarray, symbols: np.ndarray) -> np.ndarray:
        """p(symbol | history) for every row (float64): `histories` (m, order - 1) holds the
        preceding characters, oldest first, with -1 where a position has none."""
        histories = np.asarray(histories, dtype=np.int64).reshape(len(symbols), self.order - 1)
        symbols = np.asarray(symbols, dtype=np.int64)
        p = np.full(len(symbols), 1.0 / self.vocabulary)
        for k, current in enumerate(self.levels, start=1):
            context_length = k - 1
            if context_length:
                part = histories[:, histories.shape[1] - context_length :]
                known = (part >= 0).all(axis=1)
                context = codes(np.maximum(part, 0), context_length, self.vocabulary)[:, 0]
            else:
                known = np.ones(len(symbols), dtype=bool)
                context = np.zeros(len(symbols), dtype=np.int64)
            where = np.minimum(
                np.searchsorted(current.contexts, context), len(current.contexts) - 1
            )
            seen = known & (current.contexts[where] == context)
            total = np.where(seen, current.totals[where], 0)
            distinct = np.where(seen, current.distinct[where], 0)
            key = context * self.vocabulary + symbols
            found = np.minimum(np.searchsorted(current.keys, key), len(current.keys) - 1)
            count = np.where(seen & (current.keys[found] == key), current.counts[found], 0)
            d = current.discount
            safe = np.where(total > 0, total, 1)
            interpolated = np.maximum(count - d, 0) / safe + d * distinct / safe * p
            p = np.where(total > 0, interpolated, p)
        return p

    def histories(self, tokens: np.ndarray) -> np.ndarray:
        """The order - 1 characters before every position of `tokens`, -1 before the start."""
        tokens = np.asarray(tokens, dtype=np.int64)
        width = self.order - 1
        padded = np.concatenate((np.full(width, -1, dtype=np.int64), tokens))
        if width == 0:
            return np.zeros((len(tokens), 0), dtype=np.int64)
        return np.lib.stride_tricks.sliding_window_view(padded[:-1], width)

    def bits_per_character(self, tokens: np.ndarray) -> float:
        """Mean -log2 p of every character of `tokens` given its preceding characters within
        `tokens` (the first characters with the contexts they have)."""
        tokens = np.asarray(tokens, dtype=np.int64)
        p = self.probabilities(self.histories(tokens), tokens)
        return float(-np.log2(p).mean())

    def distribution(self, history: Sequence[int]) -> np.ndarray:
        """p(w | history) for every symbol w (V,): `history` holds order - 1 characters, oldest
        first, -1 for none."""
        rows = np.tile(np.asarray(history, dtype=np.int64), (self.vocabulary, 1))
        return self.probabilities(rows, np.arange(self.vocabulary))


def build_ngram(tokens: np.ndarray, order: int, vocabulary: int) -> NgramModel:
    """The interpolated Kneser-Ney model of `order` from the training characters `tokens`
    (integers in [0, vocabulary))."""
    if order < 1:
        raise ValueError("the order must be at least 1")
    tokens = np.asarray(tokens, dtype=np.int64)
    if len(tokens) < order or tokens.min() < 0 or tokens.max() >= vocabulary:
        raise ValueError("the tokens must hold at least `order` symbols in [0, vocabulary)")
    raw = {}
    for k in range(1, order + 1):
        raw[k] = np.unique(codes(tokens, k, vocabulary), return_counts=True)
    levels = []
    for k in range(1, order + 1):
        if k == order:
            keys, counts = raw[k]
        else:
            longer = raw[k + 1][0]
            keys, counts = np.unique(longer % vocabulary**k, return_counts=True)
        levels.append(level(keys, counts.astype(np.int64), k, vocabulary))
    return NgramModel(order, vocabulary, levels)


@dataclass(frozen=True)
class OrderScore:
    """One candidate order: its BPC on the validation characters, its model's memory
    (`NgramModel.nbytes`), and the seconds its build and its BPC took."""

    order: int
    validation_bpc: float
    nbytes: int
    build_seconds: float
    bpc_seconds: float


def score_order(
    train: np.ndarray,
    validation: np.ndarray,
    order: int,
    vocabulary: int,
    clock: Callable[[], float] = time.perf_counter,
) -> OrderScore:
    """Build the model of `order` on `train` and score it by its BPC on `validation`."""
    start = clock()
    model = build_ngram(train, order, vocabulary)
    built = clock()
    bpc = model.bits_per_character(validation)
    return OrderScore(order, bpc, model.nbytes, built - start, clock() - built)


def best_order(scores: Sequence[OrderScore]) -> int:
    """The order with the lowest validation BPC, the first among equal values."""
    if not scores:
        raise ValueError("no candidate orders")
    best = min(range(len(scores)), key=lambda index: (scores[index].validation_bpc, index))
    return scores[best].order


@dataclass(frozen=True)
class OrderChoice:
    """The order with the lowest validation BPC among `orders` (the first among equal values),
    with the BPC of every order."""

    order: int
    orders: tuple[int, ...]
    validation_bpc: tuple[float, ...]


def choose_order(
    train: np.ndarray,
    validation: np.ndarray,
    orders: Sequence[int],
    vocabulary: int,
) -> OrderChoice:
    """Build a model of every candidate order on `train` and choose by BPC on `validation`
    (`score_order`, one order at a time, and `best_order`)."""
    if not orders:
        raise ValueError("no candidate orders")
    scores = [score_order(train, validation, order, vocabulary) for order in orders]
    return OrderChoice(
        best_order(scores), tuple(orders), tuple(score.validation_bpc for score in scores)
    )
