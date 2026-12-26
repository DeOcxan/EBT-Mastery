"""Fingerprint of the code that computes an experiment's results.

The fingerprint is the SHA-256 of the source files that can change a result of one experiment:
the experiment's module in `equipoise.experiments` and every module of the `equipoise` package
that it imports, directly or through other `equipoise` modules, together with the `__init__.py`
of every package on the way (Python runs them on import). The imports are read from the source
with `ast`, without running it. Modules the experiment does not import are left out, so adding or
changing another experiment or task does not mark this experiment's results as stale. The files
are hashed in sorted order of their path relative to the package, each as its path, a zero byte,
its contents and a zero byte.

Exactly one file is left out of every fingerprint: `version.py`, which holds `__version__`. The
version names the release, not the code that computes a result, and every result records it in
its `environment` field; leaving it out lets a release raise the version without making any
result stale.
"""

import ast
import hashlib
from pathlib import Path

# The package is located through this file, because its source files are what the fingerprint
# hashes. No result or checkpoint path is derived from it.
PACKAGE = Path(__file__).resolve().parent
SOURCE_ROOT = PACKAGE.parent
"""The directory that holds the package (src/), against which dotted module names resolve."""
EXCLUDED = PACKAGE / "version.py"
"""The one file left out of every fingerprint (see the module docstring)."""


def _source(module: str) -> Path | None:
    """The file of `module` (a dotted name inside `equipoise`), or None if there is none."""
    path = SOURCE_ROOT.joinpath(*module.split("."))
    if path.is_dir():
        return path / "__init__.py"
    file = path.with_suffix(".py")
    return file if file.exists() else None


def _imported(path: Path) -> set[str]:
    """Dotted names of the `equipoise` modules that the file at `path` imports. Raises
    ValueError for a relative import, which the fingerprint would not follow."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level > 0:
            raise ValueError(f"{path}:{node.lineno}: relative import; use an absolute import")
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return {name for name in names if name.split(".")[0] == "equipoise" and _source(name)}


def fingerprint_files(experiment_module: str) -> list[Path]:
    """The files hashed for `experiment_module`, e.g. "regression_g2", sorted by path."""
    pending, seen = [f"equipoise.experiments.{experiment_module}"], set()
    while pending:
        module = pending.pop()
        parts = module.split(".")
        for depth in range(1, len(parts) + 1):
            name = ".".join(parts[:depth])
            if name not in seen:
                seen.add(name)
                pending.extend(_imported(_source(name)))
    files = {_source(name) for name in seen} - {EXCLUDED}
    return sorted(files, key=lambda path: path.relative_to(PACKAGE).as_posix())


def code_fingerprint(experiment_module: str) -> str:
    """SHA-256 hex digest of `fingerprint_files(experiment_module)`."""
    digest = hashlib.sha256()
    for path in fingerprint_files(experiment_module):
        digest.update(path.relative_to(PACKAGE).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()
