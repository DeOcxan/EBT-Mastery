"""Files written atomically: an interrupted write leaves no file under the final name."""

import fcntl
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO


def sync(descriptor: int) -> None:
    """Flush a file's data to the storage device: `fcntl(F_FULLFSYNC)` on Darwin, where `fsync`
    only hands the data to the drive, which may keep it in its cache; `os.fsync` elsewhere."""
    if sys.platform == "darwin":
        fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)
    else:
        os.fsync(descriptor)


def sync_path(path: Path) -> None:
    """`sync` of an existing file by its path."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        sync(descriptor)
    finally:
        os.close(descriptor)


def default_mode() -> int:
    """The mode a new file gets from `open`: 0o666 without the bits of the process's umask."""
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def write_atomically(path: Path, write: Callable[[BinaryIO], None]) -> None:
    """`write` into a unique temporary file in the directory of `path` (`tempfile.mkstemp`, so
    that two writers never share it), flushed and synced to the storage device (`sync`: on Darwin
    with F_FULLFSYNC), which then replaces `path`. The temporary file gets the mode a new file
    would get, and is removed if writing fails."""
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".part"
    )
    try:
        os.fchmod(descriptor, default_mode())
        with os.fdopen(descriptor, "wb") as file:
            write(file)
            file.flush()
            sync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def write_atomically_named(path: Path, write: Callable[[Path], None]) -> None:
    """`write` to a file of the same name as `path` in a unique temporary directory beside it
    (`tempfile.mkdtemp`), synced, which then replaces `path`. For writers whose output depends
    on the file's name: `torch.save` to a path names the archive's folder after the file, so a
    checkpoint keeps its bytes only under its own name."""
    directory = Path(tempfile.mkdtemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part"))
    temporary = directory / path.name
    try:
        write(temporary)
        os.chmod(temporary, default_mode())
        sync_path(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
        directory.rmdir()
