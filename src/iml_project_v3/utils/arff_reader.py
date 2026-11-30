"""ARFF reading for Work 3: one complete data set per name (no cross-validation folds).

``load_full_dataset`` reads ``<data_root>/<name>/<name>.arff`` when it exists.
Otherwise it rebuilds the complete data set from the ten ``*.fold.NNNNNN.test.arff``
files of Work 2: the test folds of a k-fold cross-validation partition the
data set, so their union is every instance exactly once (cmc 1473, grid 1888,
heart-statlog 270 rows). Train folds are never read.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import arff

DATASET_ALIASES: dict[str, str] = {
    "tao-grid": "grid",
    "grid": "grid",
    "heart-statlog": "heart-statlog",
    "heart": "heart-statlog",
    "cmc": "cmc",
}

_TEST_FOLD = re.compile(r"^(?P<base>.+)\.fold\.(?P<fold>\d{6})\.test\.arff$")


def _decode_arff_value(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return value.decode("utf-8")
    return value


def load_arff_table(path: str | Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load one ARFF file: DataFrame, attribute names and attribute types ("numeric"/"nominal")."""
    data, meta = arff.loadarff(path)
    names = list(meta.names())
    types = [str(t).lower() for t in meta.types()]
    rows = [{k: _decode_arff_value(v) for k, v in zip(names, row)} for row in data]
    frame = pd.DataFrame(rows, columns=names)
    for name, kind in zip(names, types):
        if kind == "nominal":
            frame[name] = frame[name].replace("?", np.nan)
    return frame, names, types


def resolve_dataset_dir(dataset_name: str, data_root: str | Path) -> tuple[Path, str]:
    """Return ``(directory, canonical name)``; accepts aliases such as ``tao-grid`` or ``heart``."""
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Data root does not exist: {root}")
    normalized = dataset_name.lower().replace("_", "-")
    for candidate in (dataset_name, DATASET_ALIASES.get(normalized, normalized)):
        if (root / candidate).is_dir():
            return root / candidate, candidate
    raise FileNotFoundError(f"Dataset directory not found for {dataset_name!r} in {root}")


def load_full_dataset(
    dataset_name: str, data_root: str | Path = "data"
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, Any]]:
    """Load a complete data set.

    Returns ``(frame, attribute_names, attribute_types, info)``; the class is the
    last attribute and is still in ``frame``. ``info`` records the source files.
    """
    directory, name = resolve_dataset_dir(dataset_name, data_root)
    single = directory / f"{name}.arff"
    if single.is_file():
        frame, names, types = load_arff_table(single)
        return frame, names, types, {"name": name, "source": "single file", "files": [str(single)]}

    folds: dict[int, Path] = {}
    for path in directory.glob("*.arff"):
        match = _TEST_FOLD.match(path.name)
        if match:
            folds[int(match.group("fold"))] = path
    if not folds:
        raise FileNotFoundError(f"No {name}.arff or *.test.arff fold files in {directory}")
    if sorted(folds) != list(range(len(folds))):
        raise ValueError(f"Test fold indices of {name!r} are not contiguous: {sorted(folds)}")

    frames, names, types = [], None, None
    for index in sorted(folds):
        frame, fold_names, fold_types = load_arff_table(folds[index])
        if names is None:
            names, types = fold_names, fold_types
        elif fold_names != names or fold_types != types:
            raise ValueError(f"Fold {index} of {name!r} has different attributes.")
        frames.append(frame)
    assert names is not None and types is not None
    frame = pd.concat(frames, ignore_index=True)
    info = {
        "name": name,
        "source": f"union of {len(folds)} test folds",
        "files": [str(folds[i]) for i in sorted(folds)],
    }
    return frame, names, types, info
