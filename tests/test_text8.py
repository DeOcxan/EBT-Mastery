"""text8: download checks, split, subsets, windows and the wikifil mapping of the
out-of-distribution text (method.md section 21).

The tests on the downloaded files run when `data/text8` (and, for the novel, `data/text/raw`)
exists and are skipped otherwise; `pytest -rs` lists the skips.
"""

import hashlib
import itertools
import shutil
import zipfile
from pathlib import Path

import pytest
import torch

from equipoise.data.batch import BatchSampler
from equipoise.tasks.characters import (
    OOD_FILE,
    OOD_SHA256,
    Vocabulary,
    gutenberg_novel,
    read_checked,
)
from equipoise.tasks.text import training_windows
from equipoise.tasks.text8 import (
    CHARACTERS,
    CONTEXT,
    SYMBOLS,
    TEST_CHARACTERS,
    TEXT8_FILE,
    TEXT8_SHA256,
    TRAIN_CHARACTERS,
    VALIDATION_CHARACTERS,
    ZIP_BYTES,
    ZIP_FILE,
    ZIP_SHA256,
    TokenWindows,
    check_text8,
    check_zip,
    download,
    load_text8,
    map_out_of_distribution,
    out_of_distribution_text8,
    split_text8,
    subset,
    unchanged_characters,
    windows,
)
from test_text_data import gutenberg

ROOT = Path(__file__).resolve().parents[1]
TEXT8 = ROOT / "data" / "text8"
RAW = ROOT / "data" / "text" / "raw"
needs_text8 = pytest.mark.skipif(
    not (TEXT8 / TEXT8_FILE).exists() or not (TEXT8 / ZIP_FILE).exists(),
    reason="data/text8 not downloaded (docs/reproducing.md, Data)",
)
needs_novel = pytest.mark.skipif(
    not (RAW / OOD_FILE).exists(), reason="data/text/raw/pg1342.txt not downloaded"
)
SYNTHETIC = "a" * TRAIN_CHARACTERS + "b" * VALIDATION_CHARACTERS + "c" * TEST_CHARACTERS
"""A 100 000 000-character text whose splits can be told apart by their letter."""

NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def wikifil_by_character(text: str) -> str:
    """An independent reading of the wikifil.pl rules, one source character at a time: each
    character of the padded text gives its output piece (a capital its small letter, a digit
    its name between spaces, a to z itself, anything else a space), and a space is written only
    if the output does not already end in one; the final space is removed."""
    out = []
    for character in " " + text + " ":
        if "A" <= character <= "Z":
            pieces = chr(ord(character) + 32)
        elif "0" <= character <= "9":
            pieces = " " + NAMES[ord(character) - ord("0")] + " "
        elif "a" <= character <= "z":
            pieces = character
        else:
            pieces = " "
        for piece in pieces:
            if piece != " ":
                out.append(piece)
            elif not out or out[-1] != " ":
                out.append(" ")
    assert out[-1] == " "
    return "".join(out[:-1])


# The wikifil mapping


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Elizabeth Bennet", " elizabeth bennet"),
        ("ABCXYZ abcxyz", " abcxyz abcxyz"),
        ("0123456789", " zero one two three four five six seven eight nine"),
        ("chapter 61", " chapter six one"),
        ("in 1813.", " in one eight one three"),
        ("a2b", " a two b"),
        ("Well, Lizzy! \"No\"; (yes) -- 'so'?", " well lizzy no yes so"),
        ("café naïve à l’œuvre Émile", " caf na ve l uvre mile"),
        ("first line\nsecond\r\nthird\n\n", " first line second third"),
        ("a    b \t\t c", " a b c"),
        ("   ", ""),
        ("", ""),
        ("_italic_ [note] *", " italic note"),
    ],
)
def test_the_mapping_by_hand(source, expected):
    assert map_out_of_distribution(source) == expected
    assert wikifil_by_character(source) == expected


def test_the_mapping_keeps_only_the_27_symbols_and_never_two_spaces():
    mapped = map_out_of_distribution("Mr. Darcy, 10 000 a year!\n“Oh!” ê 7")
    assert mapped == " mr darcy one zero zero zero zero a year oh seven"
    assert set(mapped) <= set(SYMBOLS) and "  " not in mapped


def test_unchanged_characters_count_letters_and_the_one_kept_space_of_each_stretch():
    # "ab cd": 4 letters and the space between them; the padding is not a source character.
    assert unchanged_characters("ab cd") == 5
    # "a  b": one of the two spaces is kept. "a. b": the space is kept, the full stop is not.
    assert unchanged_characters("a  b") == 3 and unchanged_characters("a. b") == 3
    # "A b": the capital is changed; " b" before it: the leading space is kept.
    assert unchanged_characters("A b") == 2 and unchanged_characters(" b") == 2
    # A capital is a letter of the stretches: both spaces of "x A b" are kept.
    assert unchanged_characters("x A b") == 4
    # A trailing space is removed by chop; "1 a": the digit is changed, the space kept.
    assert unchanged_characters("a ") == 1 and unchanged_characters("1 a") == 2


def test_the_out_of_distribution_text_is_the_mapped_novel_of_the_v1_0_body():
    raw = gutenberg("It is a truth\nuniversally acknowledged, in 1813.")
    mapped = out_of_distribution_text8(raw)
    _, novel = gutenberg_novel(raw)
    assert mapped.text == " it is a truth universally acknowledged in one eight one three"
    assert mapped.novel_characters == len(novel)
    # Changed: I, the line break, the comma, the four digits and the full stop.
    assert mapped.changed == 8 and mapped.changed_fraction == 8 / len(novel)


@needs_novel
def test_the_novel_of_pride_and_prejudice_follows_the_wikifil_rules():
    raw = read_checked(RAW / OOD_FILE, OOD_SHA256)
    body, novel = gutenberg_novel(raw)
    assert (len(body), len(novel)) == (728_749, 688_551)  # method.md section 18.1
    assert ">" not in novel  # one record for $/=">"
    mapped = out_of_distribution_text8(raw)
    assert mapped.text == wikifil_by_character(novel)
    assert set(mapped.text) == set(SYMBOLS) and "  " not in mapped.text
    assert mapped.text.startswith(" it is a truth universally acknowledged")
    for digit, name in zip("0123456789", NAMES, strict=True):
        if digit in novel:
            assert f" {name} " in mapped.text
    assert (len(mapped.text), mapped.changed) == (660_222, 53_550)


# Split, subsets and windows


def test_the_split_is_90m_5m_5m_in_order():
    train, validation, test = split_text8(SYNTHETIC)
    assert (len(train), len(validation), len(test)) == (90_000_000, 5_000_000, 5_000_000)
    assert set(train) == {"a"} and set(validation) == {"b"} and set(test) == {"c"}
    assert train + validation + test == SYNTHETIC
    with pytest.raises(ValueError, match="characters"):
        split_text8(SYNTHETIC[:-1])


def test_subsets_are_nested_prefixes_of_the_training_split_and_never_reach_held_out_text():
    train, _, _ = split_text8(SYNTHETIC)
    sizes = (1_000_000, 10_000_000, 90_000_000)
    subsets = [subset(train, size) for size in sizes]
    for size, part in zip(sizes, subsets, strict=True):
        assert part == SYNTHETIC[:size] and len(part) == size
    for smaller, larger in itertools.pairwise(subsets):
        assert larger.startswith(smaller)
    for part in subsets:
        assert "b" not in part and "c" not in part
    for size in (0, -1, TRAIN_CHARACTERS + 1):
        with pytest.raises(ValueError, match="subset"):
            subset(train, size)


def test_evaluation_windows_cover_the_split_but_its_first_and_last_63_characters():
    vocabulary = Vocabulary(SYMBOLS)
    text = ("the quick brown fox jumps over the lazy dog " * 120_000)[:TEST_CHARACTERS]
    batch = windows(text, vocabulary)
    assert batch.context.shape == batch.target.shape == (19_531, CONTEXT)
    assert vocabulary.decode(batch.context.reshape(-1)) == text[:4_999_936]
    assert vocabulary.decode(batch.target.reshape(-1)) == text[1:4_999_937]
    assert len(text) - 1 - batch.target.numel() == 63


# Checks of the downloaded files


def test_check_text8_refuses_a_wrong_length_symbol_or_double_space():
    check_text8(SYNTHETIC)
    with pytest.raises(ValueError, match="characters, expected"):
        check_text8(SYNTHETIC[:-1])
    with pytest.raises(ValueError, match="outside the 27 symbols"):
        check_text8("A" + SYNTHETIC[1:])
    with pytest.raises(ValueError, match="consecutive spaces"):
        check_text8("  " + SYNTHETIC[2:])
    assert CHARACTERS == TRAIN_CHARACTERS + VALIDATION_CHARACTERS + TEST_CHARACTERS


def test_a_resized_or_corrupt_zip_is_refused_and_left_in_place(tmp_path):
    archive = tmp_path / ZIP_FILE
    archive.write_bytes(b"\0" * (ZIP_BYTES - 1))
    with pytest.raises(ValueError, match="bytes, expected"):
        download(tmp_path)
    archive.write_bytes(b"\0" * ZIP_BYTES)
    with pytest.raises(ValueError, match="SHA-256"):
        download(tmp_path)
    assert archive.stat().st_size == ZIP_BYTES
    assert not (tmp_path / TEXT8_FILE).exists()


@needs_text8
def test_the_downloaded_files_pass_every_check():
    check_zip(TEXT8 / ZIP_FILE)
    with zipfile.ZipFile(TEXT8 / ZIP_FILE) as opened:
        assert opened.namelist() == [TEXT8_FILE]
    data = (TEXT8 / TEXT8_FILE).read_bytes()
    assert hashlib.sha256(data).hexdigest() == TEXT8_SHA256
    assert hashlib.sha256((TEXT8 / ZIP_FILE).read_bytes()).hexdigest() == ZIP_SHA256
    check_text8(data.decode("ascii"))


@needs_text8
def test_a_corrupt_extracted_file_is_refused(tmp_path):
    shutil.copyfile(TEXT8 / ZIP_FILE, tmp_path / ZIP_FILE)
    data = bytearray((TEXT8 / TEXT8_FILE).read_bytes())
    data[1] = ord("b") if data[1] != ord("b") else ord("c")
    (tmp_path / TEXT8_FILE).write_bytes(bytes(data))
    with pytest.raises(ValueError, match="SHA-256"):
        download(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        load_text8(tmp_path, RAW)
    (tmp_path / TEXT8_FILE).unlink()
    assert download(tmp_path) == tmp_path / TEXT8_FILE
    assert (tmp_path / TEXT8_FILE).read_bytes() == (TEXT8 / TEXT8_FILE).read_bytes()


@needs_text8
@needs_novel
def test_load_text8_splits_the_downloaded_file():
    data = load_text8(TEXT8, RAW)
    text = read_checked(TEXT8 / TEXT8_FILE, TEXT8_SHA256)
    assert data.vocabulary.characters == SYMBOLS and len(data.vocabulary) == 27
    assert data.train == text[:90_000_000]
    assert data.validation == text[90_000_000:95_000_000]
    assert data.test == text[95_000_000:]
    assert data.ood.text == map_out_of_distribution(
        gutenberg_novel(read_checked(RAW / OOD_FILE, OOD_SHA256))[1]
    )


def test_token_windows_give_the_rows_of_training_windows_without_storing_them():
    tokens = torch.randint(
        0, 27, (1_000,), dtype=torch.uint8, generator=torch.Generator().manual_seed(1)
    )
    windows = TokenWindows(tokens, 16)
    expected = training_windows(tokens, 16)
    assert len(windows) == len(expected) == 1_000 - 16
    index = torch.tensor([0, 5, 983, 400])
    batch = windows.rows(index)
    assert torch.equal(batch.context, expected.context[index])
    assert torch.equal(batch.target, expected.target[index])
    assert windows.tokens.untyped_storage().nbytes() == 1_000
    sampler = BatchSampler(windows, 4, torch.Generator().manual_seed(2))
    reference = BatchSampler(expected, 4, torch.Generator().manual_seed(2))
    for _ in range(3):
        a, b = sampler.next(), reference.next()
        assert torch.equal(a.context, b.context) and torch.equal(a.target, b.target)


def test_the_download_tool_refuses_another_working_directory(tmp_path, monkeypatch):
    from tools import download_text8

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        download_text8.main([])
    assert not (tmp_path / "data").exists()
