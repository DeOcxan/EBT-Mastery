"""Compressors, and the compression-ratio diagnostic (method.md sections 26.3 and 26.4).

A `Compressor` carries the window within which it finds repetitions: zlib's history buffer of
2^wbits bytes, at most 32 768 (Python's zlib documentation, wbits 9 to 15), of which matches
reach 32 768 - 262 = 32 506 bytes back (`GZIP_WINDOW`); bzip2's block of
100 000 to 900 000 bytes for levels 1 to 9, each block compressed independently (bzip2 manual,
sections 2.5 and 2.6); the LZMA2 dictionary of xz, set explicitly here. Every constructor takes
its level without a default. For the compression ratio the compressor is fixed: gzip at level 9
(design.md section 5), with an xz variant. The compressor of the normalized compression
distance is fixed with item 8 (design.md section 4.9, fixed 2026-11-29): xz at level 9 with a
64 MiB dictionary, the texts joined (`compressor` in the evaluation protocol).

The compression ratio (design.md section 5, a diagnostic only): len(bytes) / len(compressed) of
N samples joined by "\\n", over the same measure of N validation slices; each sample and slice
is at most 32 KB (32 768 bytes), the sample length of the design.
"""

import bz2
import lzma
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

GZIP_WINDOW = 2**15 - 262
"""The longest distance a gzip match reaches with zlib's largest window (wbits 15, w_size 2^15 =
32 768 bytes): MAX_DIST = w_size - MIN_LOOKAHEAD, MIN_LOOKAHEAD = MAX_MATCH + MIN_MATCH + 1 =
258 + 3 + 1 (zlib's deflate.h and zutil.h), so 32 506 bytes."""
GZIP_WBITS = 16 + zlib.MAX_WBITS
"""zlib's wbits for the gzip format (16 +) with the largest window (MAX_WBITS = 15)."""
MAX_SAMPLE_BYTES = 32_768
"""The largest sample or slice of the compression ratio: 32 KB."""


@dataclass(frozen=True)
class Compressor:
    name: str
    level: int
    window: int
    """Bytes within which the compressor finds a repetition (window, block or dictionary)."""
    compress: Callable[[bytes], bytes]

    def size(self, data: bytes) -> int:
        """The compressed size in bytes."""
        return len(self.compress(data))


def gzip_compressor(level: int) -> Compressor:
    """gzip format through zlib (wbits 31: window 2^15, gzip header with time 0), `level` 0 to 9."""

    def compress(data: bytes) -> bytes:
        stream = zlib.compressobj(level, zlib.DEFLATED, GZIP_WBITS)
        return stream.compress(data) + stream.flush()

    return Compressor("gzip", level, GZIP_WINDOW, compress)


def bzip2_compressor(level: int) -> Compressor:
    """bzip2 at `level` 1 to 9: blocks of 100 000 · level bytes."""
    if not 1 <= level <= 9:
        raise ValueError("bzip2 levels are 1 to 9")
    return Compressor("bzip2", level, 100_000 * level, lambda data: bz2.compress(data, level))


def xz_compressor(level: int, dictionary: int) -> Compressor:
    """xz (LZMA2) at preset `level` with a dictionary of `dictionary` bytes."""
    filters = [{"id": lzma.FILTER_LZMA2, "preset": level, "dict_size": dictionary}]
    return Compressor(
        "xz",
        level,
        dictionary,
        lambda data: lzma.compress(data, format=lzma.FORMAT_XZ, filters=filters),
    )


@dataclass(frozen=True)
class CompressionRatio:
    """The compression ratio of the samples and of the validation slices, and their ratio."""

    compressor: str
    level: int
    samples: int
    sample_ratio: float
    reference_ratio: float
    ratio: float


def joined(texts: Sequence[str]) -> bytes:
    """The texts joined by "\\n", as UTF-8; ValueError for a text over 32 KB."""
    encoded = [text.encode() for text in texts]
    if any(len(text) > MAX_SAMPLE_BYTES for text in encoded):
        raise ValueError(f"a sample or slice exceeds {MAX_SAMPLE_BYTES} bytes")
    return b"\n".join(encoded)


def compression_ratio(
    samples: Sequence[str], slices: Sequence[str], compressor: Compressor
) -> CompressionRatio:
    """len(bytes) / len(compressed) of the joined samples over the same of the joined validation
    slices. ValueError unless both hold the same number of texts."""
    if not samples or len(samples) != len(slices):
        raise ValueError("the samples and the validation slices must be equally many")
    sample_bytes, slice_bytes = joined(samples), joined(slices)
    sample_ratio = len(sample_bytes) / compressor.size(sample_bytes)
    reference_ratio = len(slice_bytes) / compressor.size(slice_bytes)
    return CompressionRatio(
        compressor.name,
        compressor.level,
        len(samples),
        sample_ratio,
        reference_ratio,
        sample_ratio / reference_ratio,
    )
