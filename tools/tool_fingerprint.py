"""The code fingerprint of a tools module: the SHA-256 of the files that can change what the
tool writes, by the rule of `equipoise.fingerprint`, with a module of `tools/` as the entry.

The entry and every `tools` module it imports, directly or through other `tools` modules, are
followed with the `__init__.py` of every package on the way; every `equipoise` module any of
them imports is followed as `equipoise.fingerprint` follows it (`_imported`, `_source`), so the
package's files and `version.py`'s exclusion are those of an experiment's fingerprint. Files of
the package are hashed under their path relative to the package, as in `equipoise.fingerprint`,
and files of `tools/` under their path relative to the repository (tools/...).

This module lives in `tools/`, which no module of the package imports, so it is in no
experiment's fingerprint: adding it changed none (`tests/test_tool_fingerprint.py`).
"""

import ast
import hashlib
from pathlib import Path

from equipoise.fingerprint import EXCLUDED, PACKAGE, SOURCE_ROOT, _imported, _source

REPOSITORY = SOURCE_ROOT.parent
TOOLS = "tools"


def tools_source(module: str) -> Path | None:
    """The file of the `tools` module `module` (a dotted name), or None if there is none."""
    path = REPOSITORY.joinpath(*module.split("."))
    if path.is_dir():
        return path / "__init__.py"
    file = path.with_suffix(".py")
    return file if file.exists() else None


def tools_imported(path: Path) -> set[str]:
    """Dotted names of the `tools` modules that the file at `path` imports; ValueError for a
    relative import, which the fingerprint would not follow."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level > 0:
            raise ValueError(f"{path}:{node.lineno}: relative import; use an absolute import")
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return {name for name in names if name.split(".")[0] == TOOLS and tools_source(name)}


def with_packages(module: str) -> list[str]:
    """`module` and every package on the way to it, e.g. a.b.c: a, a.b, a.b.c."""
    parts = module.split(".")
    return [".".join(parts[:depth]) for depth in range(1, len(parts) + 1)]


def tool_files(entry: str) -> list[Path]:
    """The files hashed for the tools module `entry` (e.g. "tools.v11_budget"), sorted by their
    hashed name. ValueError for an entry outside `tools`."""
    if entry.split(".")[0] != TOOLS or tools_source(entry) is None:
        raise ValueError(f"{entry} is not a module of tools/")
    tools_pending, package_pending, seen = [entry], [], set()
    while tools_pending or package_pending:
        if tools_pending:
            for name in with_packages(tools_pending.pop()):
                if name not in seen:
                    seen.add(name)
                    path = tools_source(name)
                    tools_pending.extend(tools_imported(path))
                    package_pending.extend(_imported(path))
        else:
            for name in with_packages(package_pending.pop()):
                if name not in seen:
                    seen.add(name)
                    package_pending.extend(_imported(_source(name)))
    files = {
        tools_source(name) if name.split(".")[0] == TOOLS else _source(name) for name in seen
    } - {EXCLUDED}
    return sorted(files, key=hashed_name)


def hashed_name(path: Path) -> str:
    """A package file's path relative to the package; a tools file's relative to the
    repository."""
    if path.is_relative_to(PACKAGE):
        return path.relative_to(PACKAGE).as_posix()
    return path.relative_to(REPOSITORY).as_posix()


def tool_fingerprint(entry: str) -> str:
    """SHA-256 hex digest of `tool_files(entry)`, each file as its hashed name, a zero byte, its
    contents and a zero byte, as `equipoise.fingerprint.code_fingerprint` hashes."""
    digest = hashlib.sha256()
    for path in tool_files(entry):
        digest.update(hashed_name(path).encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()
