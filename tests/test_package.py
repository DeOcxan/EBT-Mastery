"""Checks that the package imports and that the installed torch supports second-order gradients."""

import re
import tomllib
from pathlib import Path

import torch

import equipoise
import equipoise.version

PEP_440 = (
    r"([1-9][0-9]*!)?(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*))*((a|b|rc)(0|[1-9][0-9]*))?"
    r"(\.post(0|[1-9][0-9]*))?(\.dev(0|[1-9][0-9]*))?"
)
"""The canonical public version scheme of PEP 440 (its appendix B)."""


def test_the_version_follows_pep_440():
    assert re.fullmatch(PEP_440, equipoise.__version__)
    for valid in ("0.1.0", "0.2.0.dev0", "0.2.0", "1.0rc1", "2.0.post1"):
        assert re.fullmatch(PEP_440, valid)
    for invalid in ("0.2.0-dev", "v0.2.0", "0.02.0", "0.2.0.dev"):
        assert not re.fullmatch(PEP_440, invalid)


def test_the_version_has_one_source_read_by_pyproject():
    """equipoise.version holds __version__; the package re-exports it and pyproject.toml reads
    it from there."""
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert pyproject["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "equipoise.version.__version__"
    }
    assert equipoise.__version__ is equipoise.version.__version__


def test_second_order_gradient_on_cpu():
    # E(y) = w * (y - 3)^2, one step y1 = y0 - a * dE/dy, loss L = y1^2.
    # With y0 = 0, w = 0.5, a = 0.1: dE/dy = 2w(y0 - 3) = -3, y1 = 0.3, L = 0.09.
    # dL/dw = 2 * y1 * dy1/dw = 2 * 0.3 * (-a * 2 * (y0 - 3)) = 2 * 0.3 * 0.6 = 0.36.
    y0 = torch.zeros((), dtype=torch.float64, requires_grad=True)
    w = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    energy = w * (y0 - 3.0) ** 2
    (grad_y,) = torch.autograd.grad(energy, y0, create_graph=True)
    y1 = y0 - 0.1 * grad_y
    loss = y1**2
    loss.backward()
    assert torch.isclose(y1.detach(), torch.tensor(0.3, dtype=torch.float64))
    assert torch.isclose(w.grad, torch.tensor(0.36, dtype=torch.float64))
