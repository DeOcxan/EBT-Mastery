"""The protocol data files of the v1.1 text8 runs, and the form protocol values take in them and
in the records (method.md section 23.7).

The values of the full tier are data, not code: one versioned TOML file per configuration in
`src/equipoise/protocol/` (`text8_training.toml` for `ProtocolConfig`, `text8_evaluation.toml`
for `EvaluationConfig`), read by `read_config`. The code fingerprint hashes Python source only
(`fingerprint.py`), so filling a value changes no fingerprint; a record is stale when a protocol
value it depends on changed, which every record checks by the values it carries
(`ProtocolConfig.values`, `EvaluationConfig.values`). The dataclasses, `Open` and the checks
stay in code; the fast tier's test values stay in code too.

A file holds every field of its configuration once, at the top level, as `as_data` writes it: a
value open in design.md section 4.9 as `{ open = N }`, with N its item; a tuple as an array; a
dataclass (the model, the thinking) as a table of its fields; a mapping by family as a table
keyed by the family's name. A missing or an unknown field is refused, so a file cannot drift
from its configuration silently.
"""

import dataclasses
import hashlib
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

PROTOCOL_DIRECTORY = Path(__file__).resolve().parents[1] / "protocol"
"""Where the protocol data files are: src/equipoise/protocol/, inside the package, located
through this file as `fingerprint.py` locates the source."""


@dataclass(frozen=True)
class Open:
    """A value still open in design.md section 4.9, with the number of its item."""

    item: int


def open_fields(config, names) -> list[str]:
    """Each of `names` that is open in `config`, with its item."""
    return [
        f"{name} (design.md section 4.9, item {getattr(config, name).item})"
        for name in names
        if isinstance(getattr(config, name), Open)
    ]


def as_data(value):
    """`value` in the form of the protocol files and of the records (JSON): `Open` as
    {"open": item}, an enumeration as its value, a dataclass as a mapping of its fields, a
    mapping with its keys as strings (a family by its name), a tuple as a list."""
    if isinstance(value, Open):
        return {"open": value.item}
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value):
        return {f.name: as_data(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): as_data(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [as_data(item) for item in value]
    return value


def values_of(config, names) -> dict:
    """The fields `names` of `config` as `as_data` writes them, by name."""
    return {name: as_data(getattr(config, name)) for name in names}


def differing(recorded: dict | None, current: dict) -> list[str]:
    """The names whose value differs between `recorded` (a record's protocol values; None for
    a record that holds none) and `current`, sorted; a name in only one of them differs."""
    if recorded is None:
        return sorted(current)
    missing = object()
    return [
        name
        for name in sorted(set(recorded) | set(current))
        if recorded.get(name, missing) != current.get(name, missing)
    ]


def describe(names: list[str], recorded: dict | None, current: dict) -> str:
    """Each differing field with its recorded and its current value."""
    recorded = recorded or {}
    return "; ".join(
        f"{name} (recorded {recorded.get(name)!r}, now {current.get(name)!r})" for name in names
    )


def read_config[C](kind: type[C], path: Path, converters: dict[str, Callable]) -> tuple[C, str]:
    """The configuration of `kind` in the TOML file `path` and the file's SHA-256. Each field is
    `Open` where the file says `{ open = N }`, else its value through `converters[field]` (as
    read when it has none). ValueError naming every missing and every unknown field."""
    raw = path.read_bytes()
    data = tomllib.loads(raw.decode())
    names = [f.name for f in dataclasses.fields(kind)]
    missing, unknown = sorted(set(names) - set(data)), sorted(set(data) - set(names))
    if missing or unknown:
        raise ValueError(
            f"{path}: the fields differ from those of {kind.__name__}: missing {missing}, "
            f"unknown {unknown}"
        )
    values = {}
    for name in names:
        value = data[name]
        if isinstance(value, dict) and set(value) == {"open"}:
            values[name] = Open(value["open"])
        else:
            values[name] = converters.get(name, lambda read: read)(value)
    return kind(**values), hashlib.sha256(raw).hexdigest()
