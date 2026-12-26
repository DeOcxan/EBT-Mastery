r"""text8: the main dataset of v1.1, its split, subsets, windows and out-of-distribution text
(method.md section 21).

text8 is the first 100 000 000 characters of the cleaned English Wikipedia text of M. Mahoney,
"About the Test Data", <https://mattmahoney.net/dc/textdata.html>, in 27 symbols (a to z and the
space). `download` fetches `text8.zip` and extracts `text8`; both are checked by size and by
fixed SHA-256 values, and a file with another checksum is refused. Neither is stored in the
repository.

The out-of-distribution text is the novel of Pride and Prejudice, the same body as in v1.0
(`tasks/characters.py: gutenberg_novel`), mapped onto the 27 symbols by the rules of the script
`wikifil.pl` that made text8 (Appendix A of the page above). The applicable lines of the script,
quoted:

    # convert to lowercase letters and spaces, spell digits
    $_=" $_ ";
    tr/A-Z/a-z/;
    s/0/ zero /g;
    s/1/ one /g;
    s/2/ two /g;
    s/3/ three /g;
    s/4/ four /g;
    s/5/ five /g;
    s/6/ six /g;
    s/7/ seven /g;
    s/8/ eight /g;
    s/9/ nine /g;
    tr/a-z/ /cs;
    chop;
    print $_;

That is: the text is padded with a space on each side; the capitals A to Z become a to z; each
digit becomes its English name with a space on each side; every character other than a to z
becomes a space and every run of such characters one space (the complement and squeeze of
`tr/a-z/ /cs`); the last character, which is then always a space, is removed. Letters outside
A to Z, such as accented letters, are not lowercased and become spaces. The other lines of the
script handle the XML and wiki markup of the Wikipedia dump and do not apply to the novel: the
input record separator `$/=">"` (the novel contains no ">", so it is one record), the selection
of `<text ...>` elements, `#redirect` pages, the removal of tags (`s/<.*>//`), the decoding of
`&amp;`, `&lt;` and `&gt;` and the removal of the remaining `&...;` entities (the novel contains
no `&`), the removal of `<ref ...>` references, XHTML tags, `[http:` links, image options
(`|thumb`, `|left`, `|right`, `|NNNpx`), `[[image:` and `[[category:` links, language links, the
wiki URL, `{{...}}` templates and `{...}` tables. The removal of the brackets (`s/\[//g`,
`s/\]//g`) would delete the novel's 35 `]` characters (it has no `[`); each stands between a
line break or a space and a line break, inside a run of characters other than letters and
digits, so deleting it gives the same output as making it a space, and the rule is not applied.
"""

import hashlib
import re
import shutil
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor

from equipoise.data.batch import Batch
from equipoise.data.checksum import check_sha256, read_checked_bytes
from equipoise.runtime.files import write_atomically
from equipoise.tasks.characters import (
    OOD_FILE,
    OOD_SHA256,
    Vocabulary,
    evaluation_windows,
    gutenberg_novel,
    read_checked,
)

URL = "http://mattmahoney.net/dc/text8.zip"
ZIP_FILE = "text8.zip"
ZIP_BYTES = 31_344_016
ZIP_SHA256 = "a6640522afe85d1963ad56c05b0ede0a0c000dddc9671758a6cc09b7a38e5232"
TEXT8_FILE = "text8"
TEXT8_SHA256 = "6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7"
SYMBOLS = " abcdefghijklmnopqrstuvwxyz"
"""The 27 symbols, sorted by code point: the space, then a to z."""
TRAIN_CHARACTERS = 90_000_000
VALIDATION_CHARACTERS = 5_000_000
TEST_CHARACTERS = 5_000_000
CHARACTERS = TRAIN_CHARACTERS + VALIDATION_CHARACTERS + TEST_CHARACTERS
"""100 000 000."""
CONTEXT = 256
"""The context length of v1.1 (design.md section 4.9 item 3)."""

DIGIT_NAMES = {
    "0": " zero ",
    "1": " one ",
    "2": " two ",
    "3": " three ",
    "4": " four ",
    "5": " five ",
    "6": " six ",
    "7": " seven ",
    "8": " eight ",
    "9": " nine ",
}
"""`s/0/ zero /g` to `s/9/ nine /g` of wikifil.pl."""
CAPITALS = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
"""`tr/A-Z/a-z/` of wikifil.pl: the capitals A to Z only."""
LETTER_OR_DIGIT = re.compile(r"[A-Za-z0-9]")
"""A character that the mapping turns into letters: A to Z, a to z, or a digit."""


def check_text8(text: str) -> None:
    """Raises ValueError unless `text` has exactly CHARACTERS characters, all in SYMBOLS, and no
    two consecutive spaces."""
    if len(text) != CHARACTERS:
        raise ValueError(f"text8 has {len(text)} characters, expected {CHARACTERS}")
    outside = sorted(set(text) - set(SYMBOLS))
    if outside:
        raise ValueError(f"text8 has characters outside the 27 symbols: {outside[:10]}")
    if "  " in text:
        raise ValueError("text8 has two consecutive spaces")


def check_zip(path: Path) -> None:
    """Raises ValueError unless the zip has ZIP_BYTES bytes and the SHA-256 ZIP_SHA256."""
    size = path.stat().st_size
    if size != ZIP_BYTES:
        raise ValueError(f"{path}: {size} bytes, expected {ZIP_BYTES}")
    read_checked_bytes(path, ZIP_SHA256)


def refused_unless_valid(path: Path, check: Callable[[], object]) -> None:
    """Run `check`; its ValueError is raised again naming the file to delete."""
    try:
        check()
    except ValueError as error:
        raise ValueError(f"{error}; delete {path} to fetch it again") from error


def download(directory: Path) -> Path:
    """The path of `text8` in `directory`: an existing `text8` checked by `check_text8` and
    TEXT8_SHA256, without fetching anything; otherwise `text8.zip` fetched from URL unless it is
    there, checked by `check_zip`, and `text8` extracted from it and checked. A file with another
    size or checksum is refused with ValueError, which names the file to delete, and is left in
    place."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / TEXT8_FILE
    if path.exists():
        refused_unless_valid(path, lambda: check_text8(read_checked(path, TEXT8_SHA256)))
        return path
    archive = directory / ZIP_FILE
    if not archive.exists():
        with urllib.request.urlopen(URL) as response:
            write_atomically(archive, lambda file: shutil.copyfileobj(response, file))
    refused_unless_valid(archive, lambda: check_zip(archive))
    with zipfile.ZipFile(archive) as opened:
        names = opened.namelist()
        if names != [TEXT8_FILE]:
            raise ValueError(f"{archive}: members {names}, expected [{TEXT8_FILE!r}]")
        data = opened.read(TEXT8_FILE)
    check_sha256(data, TEXT8_SHA256, f"{archive}: {TEXT8_FILE}")
    check_text8(data.decode("ascii"))
    write_atomically(path, lambda file: file.write(data))
    return path


FAST_SPLIT = (90_000, 5_000, 5_000)
"""The fast tier of the v1.1 runs: the first 100 000 characters of text8, cut 90 000 / 5 000 /
5 000 in the same order (for tests and smoke runs only)."""


def split_text8(
    text: str,
    sizes: tuple[int, int, int] = (TRAIN_CHARACTERS, VALIDATION_CHARACTERS, TEST_CHARACTERS),
) -> tuple[str, str, str]:
    """The first sizes[0] characters for training, the next sizes[1] for validation and the last
    sizes[2] for test (by default the 90M/5M/5M split)."""
    if len(text) != sum(sizes):
        raise ValueError(f"{len(text)} characters, expected {sum(sizes)}")
    validation_end = sizes[0] + sizes[1]
    return text[: sizes[0]], text[sizes[0] : validation_end], text[validation_end:]


def subset(train: str, size: int) -> str:
    """The C5 subset of `size` characters: the first `size` characters of the training split
    (design.md section 4.9 item 15), so that the subsets are nested."""
    if not 0 < size <= len(train):
        raise ValueError(f"subset of {size} characters of a {len(train)}-character split")
    return train[:size]


def map_out_of_distribution(text: str) -> str:
    """`text` mapped onto the 27 symbols by the wikifil.pl rules quoted in the module
    docstring, applied in their order."""
    mapped = f" {text} ".translate(CAPITALS)
    for digit, name in DIGIT_NAMES.items():
        mapped = mapped.replace(digit, name)
    squeezed = []
    for character in mapped:
        if "a" <= character <= "z":
            squeezed.append(character)
        elif squeezed[-1:] != [" "]:
            squeezed.append(" ")
    return "".join(squeezed)[:-1]


@dataclass(frozen=True)
class MappedText:
    """The out-of-distribution text in the 27 symbols and the counts of its source."""

    text: str
    novel_characters: int
    """Characters of the novel before the mapping (`gutenberg_novel`)."""
    changed: int
    """Characters of the novel that the mapping does not keep as they are: every character
    other than a to z and the space, and every space removed by the squeeze."""

    @property
    def changed_fraction(self) -> float:
        return self.changed / self.novel_characters


def out_of_distribution_text8(raw: str) -> MappedText:
    """The novel of eBook 1342 (`gutenberg_novel`) mapped by `map_out_of_distribution`."""
    _, novel = gutenberg_novel(raw)
    return MappedText(
        text=map_out_of_distribution(novel),
        novel_characters=len(novel),
        changed=len(novel) - unchanged_characters(novel),
    )


def unchanged_characters(text: str) -> int:
    """The characters of `text` that `map_out_of_distribution` keeps as they are: every letter a
    to z, and one space of each stretch between two letters (A to Z or a to z) or digits that
    holds a space and becomes the single space of the output. The stretch after the last
    letter or digit becomes the space that `chop` removes, so none of its spaces is kept."""
    stretches = LETTER_OR_DIGIT.split(text)
    kept_spaces = sum(" " in stretch for stretch in stretches[:-1])
    return sum("a" <= character <= "z" for character in text) + kept_spaces


@dataclass(frozen=True)
class Text8Data:
    vocabulary: Vocabulary
    """The 27 symbols; a symbol's index is its rank by code point."""
    train: str
    validation: str
    test: str
    ood: MappedText
    sha256: str
    """The SHA-256 of the text the splits were cut from (`text8`, or the fast tier's slice)."""


@dataclass(frozen=True)
class TrainingSplits:
    """The training and validation splits and the vocabulary, with no test split: what tuning
    and the list-fixing pilot read (design.md section 4.9, item 28), so that no code path of
    theirs can reach the test split."""

    vocabulary: Vocabulary
    train: str
    validation: str
    sha256: str
    """The SHA-256 of the text the splits were cut from (`text8`, or the fast tier's slice)."""


def checked_splits(directory: Path, fast: bool) -> tuple[Vocabulary, tuple[str, str, str], str]:
    """The checked `text8` of `directory` cut into its three splits (the fast tier's slice with
    `fast`), its vocabulary and the SHA-256 of the text cut."""
    text = read_checked(directory / TEXT8_FILE, TEXT8_SHA256)
    if fast:
        text = text[: sum(FAST_SPLIT)]
        sha256 = hashlib.sha256(text.encode()).hexdigest()
        splits = split_text8(text, FAST_SPLIT)
    else:
        sha256, splits = TEXT8_SHA256, split_text8(text)
    vocabulary = Vocabulary.of(splits[0])
    if vocabulary.characters != SYMBOLS:
        raise ValueError(f"training vocabulary {vocabulary.characters!r}, expected {SYMBOLS!r}")
    return vocabulary, splits, sha256


def load_training_splits(directory: Path, fast: bool = False) -> TrainingSplits:
    """The training and validation splits of the checked `text8` of `directory`; the test split
    is cut off and dropped here (the whole file is read for its checksum)."""
    vocabulary, (train, validation, _), sha256 = checked_splits(directory, fast)
    return TrainingSplits(vocabulary, train, validation, sha256)


def load_text8(directory: Path, ood_directory: Path, fast: bool = False) -> Text8Data:
    """The checked `text8` of `directory`, its split (the fast tier's slice with `fast`), and
    the out-of-distribution text of the checked eBook file of `ood_directory` (with `fast`, its
    first 5 000 characters)."""
    vocabulary, (train, validation, test), sha256 = checked_splits(directory, fast)
    ood = out_of_distribution_text8(read_checked(ood_directory / OOD_FILE, OOD_SHA256))
    if fast:  # the fast tier's out-of-distribution text: as long as its test split
        ood = replace(ood, text=ood.text[: FAST_SPLIT[2]])
    return Text8Data(vocabulary, train, validation, test, ood, sha256)


def windows(text: str, vocabulary: Vocabulary) -> Batch:
    """The non-overlapping CONTEXT-character evaluation windows of `text` (`evaluation_windows`):
    floor((N - 1) / CONTEXT) rows; the first character is never a target, and the
    N - 1 - rows·CONTEXT characters after the last predicted one are not used."""
    return evaluation_windows(vocabulary.encode(text), CONTEXT)


class TokenWindows:
    """The training windows of a token tape, cut when a batch is drawn.

    The windows of `tasks.text.training_windows` are an `unfold` view of the tape; moving them to
    a device or making them contiguous stores every window: for a tape of 1 000 000 characters
    at context 256, 999 744 windows of 256 bytes, 256 MB for the contexts and as much for the
    targets (measured 26 November 2026), and about 23 GB each for the 90 000 000 characters of
    text8. Here only the tape is stored, on its device, and `rows` gathers the windows of a
    batch from it: row i of the windows starting at offset s is characters [s, s + length) as
    context and [s + 1, s + length + 1) as target, the rows of `training_windows`.
    """

    def __init__(self, tokens: Tensor, length: int) -> None:
        if len(tokens) <= length:
            raise ValueError(f"a tape of {len(tokens)} tokens has no window of {length}")
        self.tokens, self.length = tokens, length
        self.offsets = torch.arange(length + 1, device=tokens.device)

    def __len__(self) -> int:
        return len(self.tokens) - self.length

    @property
    def device(self) -> torch.device:
        return self.tokens.device

    def rows(self, index: Tensor) -> Batch:
        windows = self.tokens[index.to(self.device).unsqueeze(-1) + self.offsets]
        return Batch(context=windows[:, :-1], target=windows[:, 1:])


def training_tokens(text: str, vocabulary: Vocabulary, length: int, device) -> TokenWindows:
    """The training windows of `text` (a subset of the training split) on `device`."""
    return TokenWindows(vocabulary.encode(text).to(device), length)
