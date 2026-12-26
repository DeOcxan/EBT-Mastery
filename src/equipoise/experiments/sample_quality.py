"""The sample-quality divergences of C2 and of the pilot, defined once here with their names
(`SAMPLE_METRICS`, `sample_metric`), with the parameters of the evaluation configuration: the
character n-gram divergence and the compression-based divergence, NCD (design.md section 5, the
primary sample-quality measure; method.md sections 26.3 and 26.4).

How samples and held-out text become x and y of the NCD is a name of `PAIRINGS` chosen in the
evaluation configuration (`experiments/evaluation_config.py`), as are the compressor and its
level (design.md section 4.9, item 8).

The held-out rows the samples are compared with are random non-overlapping windows of the
held-out split (item 8, owner, 2026-11-29; `reference_windows`): the split is cut into
consecutive blocks of the sample length, and the windows are blocks drawn without replacement
from a declared seed. Reason: two adjacent contiguous slices are more alike than random places
of text8, since they share articles; windows match how samples are made, many short independent
pieces.
"""

import math
from collections.abc import Callable

import numpy as np
from torch import Tensor

from equipoise.experiments.evaluation_config import EvaluationConfig
from equipoise.metrics.compression import (
    Compressor,
    bzip2_compressor,
    gzip_compressor,
    joined,
    xz_compressor,
)
from equipoise.metrics.divergence import ncd, ngram_divergence
from equipoise.tasks.characters import Vocabulary

REFERENCE_SEED = 20261129
"""The declared seed of the positions of the held-out windows (item 8)."""


def window_starts(characters: int, rows: int, length: int, seed=REFERENCE_SEED, sets: int = 1):
    """`sets` disjoint sets of `rows` window starts, each sorted: the blocks [i · length,
    (i + 1) · length) of a text of `characters`, `sets` · `rows` of them drawn without replacement
    by `numpy.random.default_rng(seed)`. ValueError when the text holds too few blocks."""
    blocks = characters // length
    if rows < 1 or length < 1 or sets * rows > blocks:
        raise ValueError(f"{sets} × {rows} windows of {length} need {sets * rows} blocks; the text "
                         f"of {characters} characters holds {blocks}")  # fmt: skip
    drawn = np.random.default_rng(seed).choice(blocks, size=sets * rows, replace=False)
    return [np.sort(drawn[i * rows : (i + 1) * rows]) * length for i in range(sets)]


def reference_windows(
    tokens: Tensor, rows: int, length: int, seed=REFERENCE_SEED, sets: int = 1
) -> list[Tensor]:
    """The held-out windows (`rows`, `length`) of the token sequence `tokens`, one tensor per set
    of `window_starts`."""
    return [
        tokens[np.add.outer(starts, np.arange(length)).ravel()].reshape(rows, length)
        for starts in window_starts(len(tokens), rows, length, seed, sets)
    ]


def texts(rows: Tensor, vocabulary: Vocabulary) -> list[str]:
    return [vocabulary.decode(row) for row in rows]


def joined_pair(samples: list[str], reference: list[str], compressor: Compressor) -> float:
    """x = every sample joined by "\\n", y = every held-out row joined the same way."""
    return ncd(joined(samples), joined(reference), compressor).value


def per_row_pair(samples: list[str], reference: list[str], compressor: Compressor) -> float:
    """The mean over i of NCD(sample i, held-out row i), over as many rows as both have."""
    pairs = list(zip(samples, reference, strict=False))
    return math.fsum(ncd(a.encode(), b.encode(), compressor).value for a, b in pairs) / len(pairs)


PAIRINGS: dict[str, Callable[[list[str], list[str], Compressor], float]] = {
    "joined": joined_pair,
    "per_row": per_row_pair,
}
"""The ways samples and held-out text can form x and y of the NCD (item 8)."""
COMPRESSORS: dict[str, Callable[..., Compressor]] = {
    "gzip": gzip_compressor,
    "bzip2": bzip2_compressor,
    "xz": xz_compressor,
}


def compressor_of(evaluation: EvaluationConfig) -> Compressor:
    name, *arguments = evaluation.compressor
    return COMPRESSORS[name](*arguments)


def ngram_value(
    evaluation: EvaluationConfig, symbols: int, samples: Tensor, reference: Tensor
) -> float:
    """The character n-gram divergence of `samples` to the held-out `reference` rows, over
    `symbols` characters."""
    return ngram_divergence(samples, reference, evaluation.ngram_order, symbols).value


def ncd_value(
    evaluation: EvaluationConfig, vocabulary: Vocabulary, samples: Tensor, reference: Tensor
) -> float:
    """The NCD of `samples` to the held-out `reference` rows, paired as the configuration
    says."""
    pairing = PAIRINGS[evaluation.ncd_pairing]
    return pairing(
        texts(samples, vocabulary), texts(reference, vocabulary), compressor_of(evaluation)
    )


SAMPLE_METRICS = ("ngram_divergence", "ncd")
"""The metrics of samples, the primary sample-quality measure of design.md section 5 (the n-gram
divergence and the NCD), named as C2's records and the pilot's metrics name them."""


def sample_metric(
    name: str,
    evaluation: EvaluationConfig,
    characters: Vocabulary,
    symbols: int,
    samples: Tensor,
    reference: Tensor,
) -> float:
    """The sample metric `name` of `samples` to the held-out `reference` rows: the n-gram
    divergence over `symbols` characters, or the NCD of the texts `characters` decodes;
    ValueError for a name not in `SAMPLE_METRICS`."""
    if name == "ngram_divergence":
        return ngram_value(evaluation, symbols, samples, reference)
    if name == "ncd":
        return ncd_value(evaluation, characters, samples, reference)
    raise ValueError(f"no sample metric {name!r}; the sample metrics are {list(SAMPLE_METRICS)}")


def sample_metrics(
    names,
    evaluation: EvaluationConfig,
    characters: Vocabulary,
    symbols: int,
    samples: Tensor,
    reference: Tensor,
) -> dict:
    """Each sample metric of `names`, by name."""
    return {
        name: sample_metric(name, evaluation, characters, symbols, samples, reference)
        for name in names
    }
