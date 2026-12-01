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

Attribute types are not taken blindly from the ARFF header: Heart-Statlog, for
example, declares every attribute REAL although sex, chest pain type, thal, ...
are integer codes. The role of each attribute is decided in this order:

1. ``DatasetSpec.numeric`` / ``DatasetSpec.categorical`` / ``DatasetSpec.ordinal``
   (explicit, documented overrides);
2. ARFF nominal attributes stay categorical (the header enumerates their levels);
3. REAL/NUMERIC/INTEGER attributes go through :func:`infer_feature_type`, which
   looks at the values (fractional values, 0/1 flags, low-cardinality integer
   codes). The rationale per attribute is kept in ``info["type_inference"]``.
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
    """Explicit attribute roles that override the header and the type inference."""

    name: str
    categorical: tuple[str, ...] = ()
    ordinal: tuple[str, ...] = ()
    numeric: tuple[str, ...] = ()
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
        # The coded categorical attributes (sex, chest, ...) are found by the type
        # inference. ``number_of_major_vessels`` (0-3 vessels coloured by
        # fluoroscopy) looks like a low-cardinality code but is a count.
        numeric=("number_of_major_vessels",),
        description="Heart-Statlog: 6 numeric + 7 coded categorical attributes (all declared "
        "REAL, types inferred), 270 rows, 2 classes. Mixed.",
    ),
}


def infer_feature_type(series: pd.Series) -> tuple[str, str]:
    """Infer whether an attribute is ``"numeric"`` or ``"nominal"`` from its values.

    Returns ``(type, rationale)``. Rules, in order:
    non-numeric strings → nominal; any fractional value → numeric; values in
    {0, 1} → nominal (binary flag); at least 20 rows, at most 6 distinct integer
    values spanning at most 10 and fewer than 5 % distinct values → nominal
    (integer code); otherwise numeric (integer measurement or count).
    """
    non_null = series.dropna()
    if non_null.empty:
        return "numeric", "all values missing, defaulting to numeric"
    if pd.api.types.is_bool_dtype(series.dtype):
        return "nominal", "boolean values"

    values = pd.to_numeric(non_null, errors="coerce")
    if values.isna().any():
        return "nominal", "non-numeric values"
    values = values.to_numpy(np.float64)

    if not np.all(np.isclose(values, np.round(values))):
        return "numeric", "fractional values"

    levels = np.unique(values)
    n_levels, n_rows = len(levels), len(values)
    value_range = float(levels[-1] - levels[0])
    if set(levels.tolist()) <= {0.0, 1.0}:
        return "nominal", f"binary 0/1 flag ({n_levels} levels)"
    if n_rows >= 20 and n_levels <= 6 and value_range <= 10.0 and n_levels / n_rows < 0.05:
        return "nominal", f"low-cardinality integer code ({n_levels} levels, range {value_range:g})"
    return "numeric", f"integer measurement/count ({n_levels} levels)"


def _resolve_type(name: str, declared: str, column: pd.Series, spec: DatasetSpec) -> tuple[str, str]:
    """Role of one attribute: spec override, then ARFF nominal, then inference."""
    if name in spec.numeric:
        return "numeric", "DatasetSpec.numeric override"
    if name in spec.categorical or name in spec.ordinal:
        return "nominal", "DatasetSpec categorical/ordinal override"
    if declared == "nominal":
        return "nominal", "declared nominal in the ARFF header"
    kind, reason = infer_feature_type(column)
    return kind, f"inferred ({reason}); declared {declared}"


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
    if len(attribute_types) < len(attributes):
        raise ValueError("attribute_types must give a type for every attribute.")
    unknown = (set(spec.categorical) | set(spec.ordinal) | set(spec.numeric)) - set(attributes)
    if unknown:
        raise ValueError(f"DatasetSpec names unknown attributes: {sorted(unknown)}")
    conflicting = set(spec.numeric) & (set(spec.categorical) | set(spec.ordinal))
    if conflicting:
        raise ValueError(f"DatasetSpec marks attributes both numeric and categorical: {sorted(conflicting)}")
    y, class_names = _encode_class(frame)

    encoded: list[_EncodedAttribute] = []
    categorical_indices: list[int] = []
    type_inference: dict[str, str] = {}
    for position, (name, declared) in enumerate(zip(attributes, attribute_types)):
        kind, reason = _resolve_type(name, str(declared).lower(), frame[name], spec)
        type_inference[name] = reason
        if kind == "nominal":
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
            "type_inference": type_inference,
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
