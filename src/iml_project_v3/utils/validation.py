"""Argument and input validation shared by every algorithm and helper.

Uses only the standard library and NumPy, so the own implementations (K-Means,
K-Means++, K-Prototypes, FCM, PCA) can use it without importing a clustering
library. Invalid types raise ``TypeError``; invalid values raise ``ValueError``.
"""

from __future__ import annotations

import math
import secrets
from collections.abc import Collection, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "as_1d_float_array",
    "as_feature_matrix",
    "check_bool",
    "check_choice",
    "check_float",
    "check_initial_centers",
    "check_int",
    "check_int_sequence",
    "check_n_clusters_for_samples",
    "check_non_empty_str",
    "check_random_state",
    "distinct_row_indices",
    "resolve_seed",
]

_NUMBER_TYPES = (int, float, np.integer, np.floating)
_BOOL_TYPES = (bool, np.bool_)


def check_int(
    name: str,
    value: Any,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Return ``value`` as a plain int (bools rejected), within the optional bounds."""
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    result = int(value)
    if min_value is not None and max_value is not None:
        if not min_value <= result <= max_value:
            raise ValueError(f"{name} must be between {min_value} and {max_value}, got {result}.")
    elif min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {result}.")
    elif max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {result}.")
    return result


def check_float(
    name: str,
    value: Any,
    *,
    greater_than: float | None = None,
    at_least: float | None = None,
    less_than: float | None = None,
    at_most: float | None = None,
    allow_nan: bool = False,
    allow_infinite: bool = False,
) -> float:
    """Return ``value`` as a float (bools rejected) within the given bounds.

    NaN and +/-inf are rejected unless ``allow_nan`` / ``allow_infinite``; a NaN
    that is allowed skips the bound checks.
    """
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, _NUMBER_TYPES):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}.")
    result = float(value)
    if math.isnan(result):
        if allow_nan:
            return result
        raise ValueError(f"{name} must not be NaN, got {value}.")
    if math.isinf(result) and not allow_infinite:
        raise ValueError(f"{name} must be finite, got {value}.")
    if greater_than is not None and result <= greater_than:
        raise ValueError(f"{name} must be > {greater_than}, got {value}.")
    if at_least is not None and result < at_least:
        raise ValueError(f"{name} must be >= {at_least}, got {value}.")
    if less_than is not None and result >= less_than:
        raise ValueError(f"{name} must be < {less_than}, got {value}.")
    if at_most is not None and result > at_most:
        raise ValueError(f"{name} must be <= {at_most}, got {value}.")
    return result


def check_bool(name: str, value: Any) -> bool:
    """Return ``value`` as a plain bool (Python or NumPy bool only)."""
    if not isinstance(value, _BOOL_TYPES):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}.")
    return bool(value)


def check_choice(name: str, value: Any, choices: Collection[str]) -> str:
    """Return ``value`` if it is one of the string ``choices``."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}.")
    if value not in choices:
        raise ValueError(f"{name} must be one of {tuple(choices)}, got {value!r}.")
    return value


def check_non_empty_str(name: str, value: Any) -> str:
    """Return ``value`` if it is a string with at least one non-space character."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}.")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def check_random_state(random_state: Any) -> int | None:
    """``None`` or a non-negative int seed."""
    return None if random_state is None else check_int("random_state", random_state, min_value=0)


def resolve_seed(random_state: int | None) -> int:
    """The seed to use: ``random_state`` itself, or a fresh 32-bit seed that can be recorded."""
    return secrets.randbits(32) if random_state is None else random_state


def check_int_sequence(name: str, values: Any, *, min_value: int | None = None) -> list[int]:
    """Return a non-empty sequence of ints (e.g. K values or seeds) as a list."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of ints.")
    if len(values) == 0:
        raise ValueError(f"{name} must be non-empty.")
    return [check_int(name, v, min_value=min_value) for v in values]


def check_n_clusters_for_samples(n_clusters: int, n_samples: int) -> None:
    """``ValueError`` if more clusters are requested than there are samples."""
    if n_clusters > n_samples:
        raise ValueError(f"n_clusters={n_clusters} is larger than n_samples={n_samples}.")


def _as_real_float_array(value: Any, name: str, *, copy: bool) -> npt.NDArray[np.float64]:
    if value is None:
        raise TypeError(f"{name} must be a 2-D numeric array, got None.")
    try:
        raw = np.asarray(value)
        if np.iscomplexobj(raw):
            raise TypeError(f"{name} must contain real numeric values, got complex values.")
        return np.array(raw, dtype=np.float64, copy=copy, order="C")
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be convertible to a float64 array: {exc}") from exc


def as_1d_float_array(
    values: Any,
    name: str,
    *,
    allow_nan: bool = False,
    require_any_finite: bool = False,
) -> npt.NDArray[np.float64]:
    """Non-empty 1-D float64 copy of ``values`` (e.g. plotted values).

    Infinite values are always rejected; NaN only unless ``allow_nan``.
    ``require_any_finite`` additionally needs at least one finite value. Every
    invalid input raises ``ValueError``, as plotting code reports bad data.
    """
    try:
        array = _as_real_float_array(values, name, copy=True)
    except TypeError as exc:
        raise ValueError(f"{name} must be numerical: {exc}") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {array.ndim}-D.")
    if array.size == 0:
        raise ValueError(f"{name} cannot be empty.")
    if np.any(np.isinf(array)):
        raise ValueError(f"{name} cannot contain infinite values.")
    nan = np.isnan(array)
    if not allow_nan and nan.any():
        raise ValueError(f"{name} cannot contain NaN values.")
    if require_any_finite and nan.all():
        raise ValueError(f"{name} must contain at least one finite value.")
    return array


def as_feature_matrix(
    X: Any,
    name: str = "X",
    *,
    min_cols: int = 1,
    exact_cols: int | None = None,
    copy: bool = True,
) -> npt.NDArray[np.float64]:
    """Validated C-contiguous float64 matrix ``(n_samples, n_features)`` of finite values.

    With ``copy=True`` (default) the caller's array is never shared or mutated.
    """
    matrix = _as_real_float_array(X, name, copy=copy)
    if matrix.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D (n_samples, n_features), got {matrix.ndim}-D "
            f"with shape {matrix.shape}."
        )
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {matrix.shape}.")
    if exact_cols is not None and matrix.shape[1] != exact_cols:
        raise ValueError(f"{name} must have exactly {exact_cols} columns, got {matrix.shape[1]}.")
    if matrix.shape[1] < min_cols:
        raise ValueError(f"{name} must have at least {min_cols} columns, got {matrix.shape[1]}.")
    if not np.isfinite(matrix.sum()) and not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains NaN or infinite values; impute or drop them first.")
    return matrix


def check_initial_centers(
    init: Any, n_clusters: int, valid_names: Collection[str]
) -> str | npt.NDArray[np.float64]:
    """An init method name from ``valid_names``, or explicit ``(n_clusters, n_features)`` centres."""
    if isinstance(init, str):
        if init not in valid_names:
            raise ValueError(
                f"init must be one of {tuple(valid_names)} or an array of shape "
                f"(n_clusters, n_features), got {init!r}."
            )
        return init
    if init is None:
        raise TypeError(f"init must be one of {tuple(valid_names)} or an array, got None.")
    centers = _as_real_float_array(init, "init", copy=True)
    if centers.ndim != 2 or centers.shape[1] == 0:
        raise ValueError(f"init must have shape (n_clusters, n_features), got {centers.shape}.")
    if centers.shape[0] != n_clusters:
        raise ValueError(f"init has {centers.shape[0]} centres but n_clusters={n_clusters}.")
    if not np.all(np.isfinite(centers)):
        raise ValueError("init contains NaN or infinite values.")
    return centers


def distinct_row_indices(X: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    """Indices of the first occurrence of each distinct row, in data order."""
    _, first = np.unique(X, axis=0, return_index=True)
    return np.sort(first).astype(np.int64)
