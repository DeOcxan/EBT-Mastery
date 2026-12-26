"""Character-level text shared by the text tasks of v1.0 (`tasks/text.py`) and v1.1
(`tasks/text8.py`): checked reading, the vocabulary, the evaluation windows and the novel of the
out-of-distribution text (method.md sections 18 and 21)."""

import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from equipoise.data.batch import Batch
from equipoise.data.checksum import read_checked_bytes

OOD_FILE = "pg1342.txt"
OOD_SHA256 = "3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75"

GUTENBERG_START = "*** START OF THE PROJECT GUTENBERG EBOOK"
GUTENBERG_END = "*** END OF THE PROJECT GUTENBERG EBOOK"
FIRST_CHAPTER = "Chapter I.]"
"""The line that ends the illustrated heading of chapter 1 in eBook 1342."""
ILLUSTRATION = re.compile(r"\[Illustration[^\]]*\]")


def read_checked(path: Path, sha256: str) -> str:
    """The UTF-8 text of `path`, after checking its SHA-256; CRLF line ends become LF."""
    return read_checked_bytes(path, sha256).decode("utf-8").replace("\r\n", "\n")


@dataclass(frozen=True)
class Vocabulary:
    """The characters of the training split, sorted by code point; a character's index is its
    rank. There is no unknown token."""

    characters: str

    @classmethod
    def of(cls, text: str) -> "Vocabulary":
        return cls("".join(sorted(set(text))))

    def __len__(self) -> int:
        return len(self.characters)

    def encode(self, text: str) -> Tensor:
        """Indices as uint8 (at most 256 characters); raises KeyError for a character outside
        the vocabulary."""
        index = {character: i for i, character in enumerate(self.characters)}
        return torch.tensor([index[character] for character in text], dtype=torch.uint8)

    def decode(self, indices: Tensor) -> str:
        return "".join(self.characters[i] for i in indices.tolist())


def gutenberg_novel(raw: str) -> tuple[str, str]:
    """The body and the novel of the text of eBook 1342 (steps 2 to 4 of method.md section 18.1).

    Body: the lines strictly between the Gutenberg start and end markers. Novel: the body from
    the line after the first "Chapter I.]", with the illustration markers removed.
    """
    lines = raw.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith(GUTENBERG_START))
    end = next(i for i, line in enumerate(lines) if line.startswith(GUTENBERG_END))
    body = lines[start + 1 : end]
    novel = ILLUSTRATION.sub("", "\n".join(body[body.index(FIRST_CHAPTER) + 1 :]))
    return "\n".join(body), novel


def evaluation_windows(tokens: Tensor, length: int) -> Batch:
    """Non-overlapping windows: rows i hold characters [i·length, (i + 1)·length) as context
    and the following character of each position as target; floor((N - 1) / length) rows.
    Early positions of a window have a short context, the same for every model."""
    rows = (len(tokens) - 1) // length
    context = tokens[: rows * length].reshape(rows, length)
    target = tokens[1 : rows * length + 1].reshape(rows, length)
    return Batch(context=context, target=target)
