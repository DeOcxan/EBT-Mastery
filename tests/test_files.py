"""Atomic writes (`runtime/files.py`): concurrent writers, a failing writer and the file mode."""

import os
import threading
from pathlib import Path

import pytest

from equipoise.runtime.files import write_atomically


def leftovers(directory: Path, name: str) -> list[str]:
    """Temporary files of `name` left in `directory`."""
    return sorted(p.name for p in directory.iterdir() if p.name.startswith(f".{name}."))


def test_two_concurrent_writers_each_leave_a_whole_file(tmp_path):
    """Both writers hold their temporary files open at the same time: the result is one of the
    two contents, whole, and no temporary file is left."""
    target = tmp_path / "result.json"
    both_open = threading.Barrier(2, timeout=10)
    contents = {name: name.encode() * 100_000 for name in ("a", "b")}
    errors = []

    def writer(name):
        def write(file):
            file.write(contents[name][:50_000])
            both_open.wait()
            file.write(contents[name][50_000:])

        try:
            write_atomically(target, write)
        except BaseException as error:  # reported by the assertion below
            errors.append(error)

    threads = [threading.Thread(target=writer, args=(name,)) for name in contents]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert target.read_bytes() in contents.values()
    assert leftovers(tmp_path, target.name) == []


def test_a_failing_writer_leaves_the_target_and_no_temporary_file(tmp_path):
    target = tmp_path / "result.json"
    target.write_bytes(b"before")

    def write(file):
        file.write(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        write_atomically(target, write)
    assert target.read_bytes() == b"before"
    assert leftovers(tmp_path, target.name) == []


@pytest.mark.parametrize("umask", [0o022, 0o077])
def test_the_written_file_has_the_mode_of_a_new_file(tmp_path, umask):
    """0o666 without the umask's bits, as `open` gives a new file (mkstemp alone gives 0o600)."""
    previous = os.umask(umask)
    try:
        write_atomically(tmp_path / "result.json", lambda file: file.write(b"{}"))
    finally:
        os.umask(previous)
    assert (tmp_path / "result.json").stat().st_mode & 0o777 == 0o666 & ~umask
