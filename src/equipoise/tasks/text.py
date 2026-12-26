"""Character-level text: corpus, vocabulary, splits and windows (method.md 18); the bits per
character are in `metrics/likelihood.py`.

Training corpus: tiny Shakespeare, the `input.txt` of the char-rnn repository
(data/tinyshakespeare). Out-of-distribution text: Pride and Prejudice, Project Gutenberg eBook
1342, reduced to the training vocabulary by the rule of method.md section 18.1. Both files are
read from a local directory and checked by SHA-256; neither is stored in the repository.
"""

import math
from dataclasses import dataclass
from pathlib import Path

from torch import Tensor

from equipoise.data.batch import Batch
from equipoise.tasks.characters import (
    OOD_FILE,
    OOD_SHA256,
    Vocabulary,
    evaluation_windows,
    gutenberg_novel,
    read_checked,
)

CORPUS_FILE = "tinyshakespeare.txt"
CORPUS_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
TRAIN_FRACTION = 0.9

FOLDING = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)
"""Unicode quotes, dashes and the no-break space mapped to their ASCII forms."""


def split_text(text: str) -> tuple[str, str, str]:
    """Contiguous training, validation and test blocks: the first floor(0.9 N) characters, then
    the remainder halved (the validation block takes the smaller half)."""
    train = math.floor(TRAIN_FRACTION * len(text))
    validation = (len(text) - train) // 2
    return text[:train], text[train : train + validation], text[train + validation :]


@dataclass(frozen=True)
class OutOfDistributionText:
    """The evaluated out-of-distribution block and the counts of the rule that produced it."""

    block: str
    body_characters: int
    novel_characters: int
    """Characters of the novel after the illustration markers are removed (steps 3 and 4)."""
    dropped: int
    """Characters outside the vocabulary after folding (step 6)."""

    @property
    def dropped_fraction(self) -> float:
        return self.dropped / self.novel_characters


def out_of_distribution_text(
    raw: str, vocabulary: Vocabulary, length: int
) -> OutOfDistributionText:
    """The rule of method.md section 18.1, applied to the text of eBook 1342.

    Body between the Gutenberg markers; novel from the line after the first "Chapter I.]";
    illustration markers removed; quotes, dashes and the no-break space folded to ASCII;
    characters outside `vocabulary` dropped; the first `length` characters kept.
    """
    body, novel = gutenberg_novel(raw)
    folded = novel.translate(FOLDING)
    allowed = set(vocabulary.characters)
    kept = "".join(character for character in folded if character in allowed)
    if len(kept) < length:
        raise ValueError(f"only {len(kept)} characters remain, {length} requested")
    return OutOfDistributionText(
        block=kept[:length],
        body_characters=len(body),
        novel_characters=len(novel),
        dropped=len(folded) - len(kept),
    )


def training_windows(tokens: Tensor, length: int) -> Batch:
    """Every window of `length` characters (context) with the next character of each position
    (target): one row per start offset 0, ..., N - length - 1."""
    windows = tokens.unfold(0, length + 1, 1)
    return Batch(context=windows[:, :-1], target=windows[:, 1:])


@dataclass(frozen=True)
class TextData:
    vocabulary: Vocabulary
    train: Batch
    """Every training window (`training_windows`), uint8."""
    validation: Batch
    test: Batch
    ood: Batch
    """The out-of-distribution block in evaluation windows."""
    ood_text: OutOfDistributionText


def make_data(corpus: str, ood_raw: str, length: int) -> TextData:
    """Splits, vocabulary and windows of `corpus`, and the out-of-distribution block of
    `ood_raw` with the length of the test split."""
    train, validation, test = split_text(corpus)
    vocabulary = Vocabulary.of(train)
    ood = out_of_distribution_text(ood_raw, vocabulary, len(test))
    return TextData(
        vocabulary=vocabulary,
        train=training_windows(vocabulary.encode(train), length),
        validation=evaluation_windows(vocabulary.encode(validation), length),
        test=evaluation_windows(vocabulary.encode(test), length),
        ood=evaluation_windows(vocabulary.encode(ood.block), length),
        ood_text=ood,
    )


def load_data(directory: Path, length: int) -> TextData:
    """`make_data` of the checked files in `directory`; the eBook file is required."""
    corpus = read_checked(directory / CORPUS_FILE, CORPUS_SHA256)
    return make_data(corpus, read_checked(directory / OOD_FILE, OOD_SHA256), length)
