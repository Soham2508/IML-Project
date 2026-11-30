"""One preprocessing for every algorithm (assignment Task 8).

The class attribute is removed from the features and kept apart (``y``); it is
only used after clustering, for external evaluation.

Two views of the same rows are produced:

``X`` (numeric representation, used by DBSCAN, BIRCH, K-Means, K-Means++, FCM,
PCA and Isomap)
    * numeric attributes: median imputation, then min-max scaling to [0, 1];
    * binary categorical attributes: one 0/1 column;
    * ordinal categorical attributes (``encoding="ordinal"``, the default):
      the rank of the level scaled to [0, 1], so the order is kept;
    * other categorical attributes: one-hot (one 0/1 column per level).
    Categorical attributes are imputed with the mode first. Every column lies
    in [0, 1], so no attribute dominates the Euclidean distance by its units.
    ``encoding="onehot"`` one-hot encodes the ordinal attributes too.

``X_mixed`` (used by K-Prototypes, which needs the categories themselves)
    numeric attributes as above and categorical attributes as integer level
    codes 0..m-1; ``categorical_indices`` lists the categorical columns.

Which attributes are categorical comes from the ARFF header (nominal
attributes) plus ``DatasetSpec.categorical``: Heart-Statlog stores its coded
attributes (sex, chest pain type, ...) as REAL, but they are categorical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from iml_project_v3.utils.arff_reader import load_full_dataset

VALID_ENCODINGS = ("ordinal", "onehot")


@dataclass(frozen=True)
class DatasetSpec:
    """Attribute roles that the ARFF header does not state."""

    name: str
    categorical: tuple[str, ...] = ()
    ordinal: tuple[str, ...] = ()
    description: str = ""


DATASET_SPECS: dict[str, DatasetSpec] = {
    "cmc": DatasetSpec(
        "cmc",
        ordinal=("weducation", "heducation", "living_index"),
        description="Contraceptive method choice: 2 numeric + 7 nominal (3 ordinal, 3 binary) "
        "attributes, 1473 rows, 3 classes. Mixed.",
    ),
    "grid": DatasetSpec(
        "grid",
        description="TAO-Grid: 2 numeric attributes, 1888 rows, 2 classes. Numeric only.",
    ),
    "heart-statlog": DatasetSpec(
        "heart-statlog",
        categorical=(
            "sex",
            "chest",
            "fasting_blood_sugar",
            "resting_electrocardiographic_results",
            "exercise_induced_angina",
            "slope",
            "thal",
        ),
        description="Heart-Statlog: 6 numeric + 7 coded categorical attributes (stored as REAL), "
        "270 rows, 2 classes. Mixed.",
    ),
}


@dataclass
class PreparedDataset:
    name: str
    X: npt.NDArray[np.float64]
    feature_names: list[str]
    y: npt.NDArray[np.int64]
    class_names: list[str]
    X_mixed: npt.NDArray[np.float64]
    attribute_names: list[str]
    categorical_indices: list[int]
    encoding: str
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    def summary(self) -> str:
        n_cat = len(self.categorical_indices)
        return (
            f"{self.name}: {self.n_samples} rows, {len(self.attribute_names)} attributes "
            f"({len(self.attribute_names) - n_cat} numeric, {n_cat} categorical), "
            f"{len(self.class_names)} classes; encoded with '{self.encoding}' into "
            f"{self.X.shape[1]} columns; {self.info.get('n_missing', 0)} missing values imputed."
        )


def _sorted_levels(values: pd.Series) -> list[Any]:
    levels = list(pd.unique(values.dropna()))
    try:
        return sorted(levels, key=float)
    except (TypeError, ValueError):
        return sorted(levels, key=str)


@dataclass
class _EncodedAttribute:
    """One attribute in both views: columns of ``X`` and one column of ``X_mixed``."""

    block: npt.NDArray[np.float64]
    feature_names: list[str]
    mixed_column: npt.NDArray[np.float64]
    role: str


def _encode_numeric(name: str, column: pd.Series) -> _EncodedAttribute:
    """Median imputation, then min-max scaling to [0, 1] (a constant column becomes 0)."""
    values = pd.to_numeric(column, errors="raise").astype(np.float64)
    values = values.fillna(values.median()).to_numpy()
    low, span = values.min(), np.ptp(values)
    scaled = (values - low) / span if span > 0 else np.zeros(len(values))
    return _EncodedAttribute(scaled[:, None], [name], scaled, "numeric")


def _encode_categorical(name: str, column: pd.Series, keep_order: bool) -> _EncodedAttribute:
    """Mode imputation; binary → one 0/1 column, ordinal (``keep_order``) → scaled rank, else one-hot."""
    if column.isna().any():
        column = column.fillna(column.mode(dropna=True).iloc[0])
    levels = _sorted_levels(column)
    codes = column.map({level: i for i, level in enumerate(levels)}).to_numpy(np.float64)
    if len(levels) <= 2:
        return _EncodedAttribute(codes[:, None], [name], codes, "binary")
    if keep_order:
        return _EncodedAttribute((codes / (len(levels) - 1))[:, None], [name], codes, "ordinal")
    one_hot = np.eye(len(levels))[codes.astype(int)]
    return _EncodedAttribute(one_hot, [f"{name}={level}" for level in levels], codes, "one-hot")


def _encode_class(frame: pd.DataFrame) -> tuple[npt.NDArray[np.int64], list[str]]:
    class_column = frame[frame.columns[-1]]
    if class_column.isna().any():
        raise ValueError("The class attribute has missing values.")
    levels = _sorted_levels(class_column)
    y = class_column.map({level: i for i, level in enumerate(levels)}).to_numpy(dtype=np.int64)
    return y, [str(level) for level in levels]


def encode_frame(
    frame: pd.DataFrame,
    attribute_types: list[str],
    spec: DatasetSpec,
    encoding: str = "ordinal",
) -> PreparedDataset:
    """Encode a loaded ARFF table whose last column is the class."""
    if encoding not in VALID_ENCODINGS:
        raise ValueError(f"encoding must be one of {VALID_ENCODINGS}, got {encoding!r}.")
    if frame.shape[1] < 2:
        raise ValueError("The table needs at least one attribute and the class column.")
    attributes = list(frame.columns[:-1])
    unknown = (set(spec.categorical) | set(spec.ordinal)) - set(attributes)
    if unknown:
        raise ValueError(f"DatasetSpec names unknown attributes: {sorted(unknown)}")
    y, class_names = _encode_class(frame)

    encoded: list[_EncodedAttribute] = []
    categorical_indices: list[int] = []
    for position, (name, kind) in enumerate(zip(attributes, attribute_types)):
        if kind == "nominal" or name in spec.categorical or name in spec.ordinal:
            keep_order = encoding == "ordinal" and name in spec.ordinal
            encoded.append(_encode_categorical(name, frame[name], keep_order))
            categorical_indices.append(position)
        else:
            encoded.append(_encode_numeric(name, frame[name]))

    return PreparedDataset(
        name=spec.name,
        X=np.hstack([a.block for a in encoded]).astype(np.float64),
        feature_names=[f for a in encoded for f in a.feature_names],
        y=y,
        class_names=class_names,
        X_mixed=np.column_stack([a.mixed_column for a in encoded]).astype(np.float64),
        attribute_names=attributes,
        categorical_indices=categorical_indices,
        encoding=encoding,
        info={
            "class_attribute": frame.columns[-1],
            "attribute_roles": {name: a.role for name, a in zip(attributes, encoded)},
            "n_missing": int(frame[attributes].isna().sum().sum()),
            "description": spec.description,
        },
    )


def prepare_dataset(
    dataset_name: str, data_root: str = "data", encoding: str = "ordinal"
) -> PreparedDataset:
    """Load a full data set and encode it (see the module docstring)."""
    frame, _, types, source = load_full_dataset(dataset_name, data_root)
    name = source["name"]
    spec = DATASET_SPECS.get(name, DatasetSpec(name))
    prepared = encode_frame(frame, types, spec, encoding)
    prepared.info.update({"source": source["source"], "files": source["files"]})
    return prepared
