"""M11: how representative the C5 prefixes of the training split are (Stage 1, M11; design.md
section 4.9, items 15 and 28; owner, 2026-11-28).

For each candidate prefix size (item 5 fixes the sizes; they are arguments) and for the
validation split, against the whole training split, which is the reference (its own 90M prefix
is the split and is left out of the percentile):

- the Jensen–Shannon divergence of the word-unigram distributions
  (`metrics.divergence.word_unigram_counts`) and of the hashed character 3-gram distributions in
  2^20 buckets (`hashed_ngram_counts`), `jensen_shannon`;
- the same divergence for 200 random slices of the training split of the same size, starting at
  uniform positions drawn from a declared seed (`SEED`), and the prefix's percentile among them:
  the share of slices whose divergence is at most the prefix's;
- the vocabulary coverage, token-weighted (the share of the training split's word tokens whose
  type occurs in the prefix) and type-weighted (the share of its word types).

Only the training and validation splits are read (`tasks.text8.load_training_splits`), never
the test split. Each size, and the validation split, is a setting; prefixes.json is rewritten
whole after each.
"""

import argparse
from pathlib import Path

import numpy as np

from equipoise.experiments.units import Deadline
from equipoise.metrics.divergence import hashed_ngram_counts, jensen_shannon, word_unigram_counts
from equipoise.results import read_json, write_json
from equipoise.tasks.text8 import load_training_splits, subset
from tools.v11_budget.common import run_settings

RECORD = "prefixes.json"
SLICES = 200
BUCKETS = 2**20
NGRAM = 3
SEED = 20261128
VALIDATION = "validation"


def distributions(text: str) -> tuple[dict, np.ndarray]:
    return word_unigram_counts(text), hashed_ngram_counts(text, NGRAM, BUCKETS)


def divergences(words: dict, grams: np.ndarray, reference: tuple[dict, np.ndarray]) -> dict:
    keys = sorted(set(words) | set(reference[0]))
    p = np.array([words.get(k, 0) for k in keys], dtype=np.float64)
    q = np.array([reference[0].get(k, 0) for k in keys], dtype=np.float64)
    return {"words": jensen_shannon(p, q), "char3": jensen_shannon(grams, reference[1])}


def coverage(words: dict, reference: dict) -> dict:
    total = sum(reference.values())
    return {
        "token_weighted": sum(count for word, count in reference.items() if word in words) / total,
        "type_weighted": sum(1 for word in reference if word in words) / len(reference),
    }


def measure(text: str, train: str, reference, generator: np.random.Generator) -> dict:
    """The divergences and coverage of `text` against the training split, with those of
    SLICES random slices of its size and the percentiles."""
    words, grams = distributions(text)
    own = divergences(words, grams, reference)
    starts = generator.integers(0, len(train) - len(text) + 1, SLICES)
    slices = [divergences(*distributions(train[s : s + len(text)]), reference) for s in starts]
    return {
        "characters": len(text), "divergence": own, "coverage": coverage(words, reference[0]),
        "slice_divergences": {k: [d[k] for d in slices] for k in own},
        "percentile": {k: sum(d[k] <= own[k] for d in slices) / SLICES for k in own},
        "slice_starts": [int(s) for s in starts],
    }  # fmt: skip


def run(args: argparse.Namespace) -> bool:
    out = args.output
    path = out / RECORD
    splits = load_training_splits(args.data)
    whole = len(splits.train)
    sizes = [size for size in args.sizes if size != whole]
    if any(size > whole for size in sizes):
        raise SystemExit(f"error: a prefix size exceeds the training split's {whole} characters")
    recorded = read_json(path) if path.exists() else {
        "reference_characters": whole, "slices": SLICES, "buckets": BUCKETS, "ngram": NGRAM,
        "seed": SEED, "data_sha256": splits.sha256, "measured": {},
    }  # fmt: skip
    reference = distributions(splits.train)

    def setting(index: int, name: str, text_of):
        def run_one() -> None:
            generator = np.random.default_rng([SEED, index])
            recorded["measured"][name] = measure(text_of(), splits.train, reference, generator)
            write_json(path, recorded)

        return name, run_one

    settings = [
        setting(index, str(size), lambda s=size: subset(splits.train, s))
        for index, size in enumerate(sizes)
    ]
    settings.append(setting(len(sizes), VALIDATION, lambda: splits.validation))
    return run_settings(settings, set(recorded["measured"]), Deadline(args.max_hours))


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000_000, 10_000_000],
                        help="candidate prefix sizes in characters (item 5)")  # fmt: skip
    parser.add_argument("--data", type=Path, default=Path("data/text8"))
