"""Files checked by their SHA-256 before use: every data file of the tasks is read through here."""

import hashlib
from pathlib import Path


def check_sha256(data: bytes, sha256: str, source: str) -> bytes:
    """`data` unchanged if its SHA-256 is `sha256`; ValueError naming `source` otherwise."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"{source}: SHA-256 {digest}, expected {sha256}")
    return data


def read_checked_bytes(path: Path, sha256: str) -> bytes:
    """The bytes of `path`, after checking its SHA-256; ValueError for another checksum."""
    return check_sha256(path.read_bytes(), sha256, str(path))
