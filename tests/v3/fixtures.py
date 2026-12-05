"""Synthetic ARFF data sets and shared helpers for the v3 tests."""

from __future__ import annotations

import ast
import inspect
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

import numpy as np

from iml_project_v3.utils.preprocessing import PreparedDataset, prepare_dataset

CENTERS = ((0.0, 0.0), (5.0, 5.0), (0.0, 8.0))
COLORS = ("red", "green", "blue")
CLASSES = ("x", "y", "z")


def toy_rows(n_per_group: int = 20, seed: int = 0) -> list[tuple[float, float, str, str]]:
    """Three groups: numeric blobs ``a, b``, a nominal ``color`` and the class."""
    rng = np.random.default_rng(seed)
    rows = []
    for (cx, cy), color, label in zip(CENTERS, COLORS, CLASSES):
        for a, b in rng.normal((cx, cy), 0.4, size=(n_per_group, 2)):
            rows.append((round(float(a), 4), round(float(b), 4), color, label))
    return rows


def arff_text(rows: list[tuple[float, float, str, str]], relation: str = "toy") -> str:
    lines = [
        f"@RELATION {relation}",
        "@ATTRIBUTE a REAL",
        "@ATTRIBUTE b REAL",
        "@ATTRIBUTE color {red,green,blue}",
        "@ATTRIBUTE class {x,y,z}",
        "@DATA",
    ]
    lines += [",".join(str(v) for v in row) for row in rows]
    return "\n".join(lines) + "\n"


def write_toy_dataset(root: Path, name: str = "toy", n_per_group: int = 20) -> Path:
    """Write ``root/name/name.arff`` and return the data root."""
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.arff").write_text(arff_text(toy_rows(n_per_group), name))
    return root


def write_toy_folds(root: Path, name: str = "toyfolds", n_folds: int = 3) -> list[tuple]:
    """Write ``n_folds`` test-fold files (plus decoy train files) and return all rows."""
    rows = toy_rows(10)
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    for fold in range(n_folds):
        part = rows[fold::n_folds]
        (directory / f"{name}.fold.{fold:06d}.test.arff").write_text(arff_text(part, name))
        (directory / f"{name}.fold.{fold:06d}.train.arff").write_text(arff_text(rows, name))
    return rows


class ToyDatasetTestCase(unittest.TestCase):
    """Writes the toy data set once per test class: ``cls.root`` (data root) and ``cls.dataset``."""

    root: Path
    dataset: PreparedDataset

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = write_toy_dataset(Path(cls._tmp.name))
        cls.dataset = prepare_dataset("toy", str(cls.root))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()


def imported_modules(module: ModuleType) -> set[str]:
    """Full dotted names of every module ``module`` imports (read from its source with ``ast``)."""
    tree = ast.parse(Path(inspect.getfile(module)).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def imported_top_level_modules(module: ModuleType) -> set[str]:
    """Top-level packages imported by ``module`` (e.g. ``numpy`` for ``numpy.typing``)."""
    return {name.split(".")[0] for name in imported_modules(module)}
