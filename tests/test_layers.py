"""No module imports from a layer above its own (method.md, Code structure).

The layers, bottom to top: (1) infrastructure, (2) data, (3) compute, (4) energy, (5) models,
(6) training, inference and metrics, (7) tasks, (8) experiments, (9) tools. Imports are read
with `ast`, as the code fingerprint reads them, and every module of the package and of tools/
must belong to a layer. A relative import fails, as in the code fingerprint. Within layer 6,
training/ may import inference/ and never the reverse, metrics/ may import inference/ and never
training/, and inference/ imports neither training/ nor metrics/. The task modules that
`inference_g3_g4` loads by name with importlib, which `ast` does not see, count as its imports.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "equipoise"
TOOLS = ROOT / "tools"
LAYERS = (
    (1, ("equipoise", "equipoise.runtime", "equipoise.version", "equipoise.fingerprint",
         "equipoise.results", "equipoise.statistics", "equipoise.config",
         "equipoise.checkpoints")),
    (2, ("equipoise.data",)),
    (3, ("equipoise.compute",)),
    (4, ("equipoise.energy",)),
    (5, ("equipoise.models",)),
    (6, ("equipoise.training", "equipoise.inference", "equipoise.metrics")),
    (7, ("equipoise.tasks",)),
    (8, ("equipoise.experiments",)),
    (9, ("tools",)),
)  # fmt: skip
"""Each layer with the packages and modules it holds. A module belongs to the longest prefix
listed; `equipoise` alone is the package's own __init__.py."""


def layer(module: str) -> int:
    """The layer of a dotted module name; KeyError for a module of no layer."""
    found = [
        (len(prefix), number)
        for number, prefixes in LAYERS
        for prefix in prefixes
        if module == prefix or (prefix != "equipoise" and module.startswith(prefix + "."))
    ]
    if not found:
        raise KeyError(f"{module} belongs to no layer")
    return max(found)[1]


def modules() -> dict[str, Path]:
    """Every module of the package and of tools/, by dotted name."""
    found = {}
    for base, top in ((PACKAGE, "equipoise"), (TOOLS, "tools")):
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            parts = [top, *path.relative_to(base).with_suffix("").parts]
            if parts[-1] == "__init__":
                parts = parts[:-1]
            found[".".join(parts)] = path
    return found


def imported(path: Path, known: dict[str, Path]) -> set[str]:
    """The modules of the package and of tools/ that the file imports (for `from a import b`,
    a.b if that is a module, else a). ValueError for a relative import."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level > 0:
            raise ValueError(f"{path}: relative import in line {node.lineno}")
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                full = f"{node.module}.{alias.name}"
                names.add(full if full in known else node.module)
    return {name for name in names if name.split(".")[0] in ("equipoise", "tools")}


MODULES = modules()


def test_the_module_list_holds_the_package_and_the_tools():
    assert len(MODULES) > 50
    known = {
        "equipoise",
        "equipoise.version",
        "equipoise.data.checksum",
        "equipoise.energy.thinking",
        "equipoise.tasks.text8",
        "equipoise.experiments.inference_g3_g4",
        "tools.report_common",
    }
    assert known <= set(MODULES)


def test_every_module_belongs_to_a_layer():
    for name in MODULES:
        layer(name)


def test_a_relative_import_fails(tmp_path):
    path = tmp_path / "module.py"
    path.write_text("from . import sibling\n")
    with pytest.raises(ValueError, match="relative import"):
        imported(path, MODULES)
    for path in MODULES.values():
        imported(path, MODULES)


def dynamic_imports() -> dict[str, set[str]]:
    """The imports `ast` does not see: `inference_g3_g4` loads its task modules by name."""
    from equipoise.experiments.inference_g3_g4 import TASK_MODULES

    names = {f"equipoise.experiments.{module}" for module in TASK_MODULES.values()}
    return {"equipoise.experiments.inference_g3_g4": names}


def import_graph() -> dict[str, set[str]]:
    """Every module with the modules it imports, the dynamic imports included."""
    graph = {name: imported(path, MODULES) for name, path in MODULES.items()}
    for name, loaded in dynamic_imports().items():
        graph[name] |= loaded
    return graph


GRAPH = import_graph()


def upward(graph: dict[str, set[str]]) -> list[str]:
    """Every import of a module from a layer above its own."""
    return sorted(
        f"{module} (layer {layer(module)}) imports {name} (layer {layer(name)})"
        for module, names in graph.items()
        for name in names
        if layer(name) > layer(module)
    )


def inside(name: str, package: str) -> bool:
    return name == package or name.startswith(package + ".")


def forbidden(graph: dict[str, set[str]], importer: str, imported_packages: tuple[str, ...]):
    """Every import by a module of package `importer` of a module of `imported_packages`."""
    return sorted(
        f"{module} imports {name}"
        for module, names in graph.items()
        if inside(module, importer)
        for name in names
        if any(inside(name, package) for package in imported_packages)
    )


def test_no_module_imports_from_a_layer_above_its_own():
    found = upward(GRAPH)
    assert not found, "\n".join(found)


def test_inference_imports_neither_training_nor_metrics():
    found = forbidden(GRAPH, "equipoise.inference", ("equipoise.training", "equipoise.metrics"))
    assert not found, "\n".join(found)


def test_metrics_never_import_training():
    found = forbidden(GRAPH, "equipoise.metrics", ("equipoise.training",))
    assert not found, "\n".join(found)


def test_the_task_modules_loaded_by_name_exist_and_their_imports_are_checked():
    """Each module `inference_g3_g4` loads by name exists, and a dynamic import from a layer
    above is reported as an ordinary one would be."""
    loaded = dynamic_imports()["equipoise.experiments.inference_g3_g4"]
    assert loaded and loaded <= set(MODULES)
    assert loaded <= GRAPH["equipoise.experiments.inference_g3_g4"]
    graph = {"equipoise.experiments.inference_g3_g4": {"tools.g5_report"}, "tools.g5_report": set()}
    assert upward(graph) == [
        "equipoise.experiments.inference_g3_g4 (layer 8) imports tools.g5_report (layer 9)"
    ]


def test_the_violation_lists_name_every_forbidden_import():
    graph = {
        "equipoise.inference.sampling": {"equipoise.metrics.ngram", "equipoise.training.log"},
        "equipoise.metrics.ngram": {"equipoise.training.log", "equipoise.inference.sampling"},
        "equipoise.training.log": {"equipoise.inference.sampling"},
    }
    inference = forbidden(graph, "equipoise.inference", ("equipoise.training", "equipoise.metrics"))
    assert inference == [
        "equipoise.inference.sampling imports equipoise.metrics.ngram",
        "equipoise.inference.sampling imports equipoise.training.log",
    ]
    assert forbidden(graph, "equipoise.metrics", ("equipoise.training",)) == [
        "equipoise.metrics.ngram imports equipoise.training.log"
    ]
    assert upward({"equipoise.models.mlp": {"equipoise.tasks.text"}, "equipoise.tasks.text": set()})


def test_the_layer_function_rejects_a_module_of_no_layer_and_orders_the_layers():
    with pytest.raises(KeyError):
        layer("equipoise_other.module")
    assert layer("equipoise") == layer("equipoise.version") == 1
    assert layer("equipoise.energy.thinking") < layer("equipoise.models.mlp")
    assert layer("equipoise.models.mlp") < layer("equipoise.training.trainer")
    assert layer("equipoise.tasks.text") < layer("equipoise.experiments.text_lm") < layer("tools")


def test_an_import_from_a_higher_layer_is_found(tmp_path):
    """A models module that imported the runner would break the order."""
    path = tmp_path / "module.py"
    path.write_text("from equipoise.experiments import runner\nimport equipoise.energy.thinking\n")
    found = imported(path, MODULES)
    assert found == {"equipoise.experiments.runner", "equipoise.energy.thinking"}
    assert max(layer(name) for name in found) > layer("equipoise.models.mlp")
