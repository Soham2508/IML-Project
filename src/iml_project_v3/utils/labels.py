"""Label vectors shared by the algorithms, the evaluator and the plots.

Noise convention: the integer label ``NOISE_LABEL = -1`` (DBSCAN). ``is_noise_label``
tests one value (ints only); ``noise_mask`` tests a whole vector and also treats a
float ``-1.0`` as noise, so numeric label arrays of any dtype behave the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "NOISE_LABEL",
    "LabelSummary",
    "as_label_vector",
    "check_same_length",
    "is_noise_label",
    "noise_mask",
    "summarize_labels",
    "unique_labels_ordered",
]

NOISE_LABEL: int = -1


def is_noise_label(label: Any) -> bool:
    """True iff ``label`` is the integer noise label ``-1`` (bools and floats are not noise)."""
    return (
        not isinstance(label, (bool, np.bool_))
        and isinstance(label, (int, np.integer))
        and int(label) == NOISE_LABEL
    )


def noise_mask(labels: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    """True where a label is the noise label ``-1`` (numeric labels only; strings are never noise)."""
    if labels.dtype.kind in "iuf":
        return labels == NOISE_LABEL
    if labels.dtype == object:
        return np.fromiter((is_noise_label(v) for v in labels), dtype=bool, count=labels.shape[0])
    return np.zeros(labels.shape[0], dtype=bool)


def as_label_vector(
    labels: Any, name: str = "labels", *, n_samples: int | None = None
) -> npt.NDArray[Any]:
    """Validated non-empty 1-D label array; bytes are decoded, NaN/inf/None rejected.

    ``n_samples`` additionally requires that many labels.
    """
    if labels is None:
        raise TypeError(f"{name} must be an array, got None")
    arr = np.asarray(labels)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    # ARFF readers (scipy.io.arff) return nominal classes as bytes; sklearn rejects them.
    if arr.dtype.kind == "S" or (arr.dtype == object and any(isinstance(v, bytes) for v in arr)):
        arr = np.array(
            [v.decode("utf-8") if isinstance(v, bytes) else v for v in arr], dtype=object
        )
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite labels")
    if arr.dtype == object:
        for v in arr:
            if v is None:
                raise ValueError(f"{name} cannot contain None values")
            if isinstance(v, (float, np.floating)) and not np.isfinite(v):
                raise ValueError(f"{name} contains NaN or infinite labels")
    if n_samples is not None:
        check_same_length(n_samples, arr, name, "the number of samples")
    return arr


def check_same_length(n: int, labels: npt.NDArray[Any], name: str, other: str) -> None:
    """``ValueError`` unless ``labels`` has ``n`` elements."""
    if labels.shape[0] != n:
        raise ValueError(
            f"{name} has {labels.shape[0]} elements but {other} has {n}; lengths must match"
        )


def unique_labels_ordered(labels: npt.NDArray[Any]) -> list[Any]:
    """Distinct labels, sorted if comparable, else in first-seen order."""
    try:
        return list(np.unique(labels))
    except TypeError:
        return list(dict.fromkeys(labels.tolist()))


@dataclass(frozen=True)
class LabelSummary:
    """Clusters found in a label vector (noise excluded)."""

    n_clusters: int
    n_noise: int
    cluster_sizes: dict[int, int]


def summarize_labels(labels: npt.NDArray[np.int64]) -> LabelSummary:
    """Number of clusters, noise count and ``{cluster id: size}`` (sorted by id)."""
    ids, counts = np.unique(labels, return_counts=True)
    noise = ids == NOISE_LABEL
    return LabelSummary(
        n_clusters=int((~noise).sum()),
        n_noise=int(counts[noise].sum()),
        cluster_sizes={int(c): int(n) for c, n in zip(ids[~noise], counts[~noise])},
    )
