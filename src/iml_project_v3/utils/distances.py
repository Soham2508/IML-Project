"""Vectorised NumPy distance matrices for the NumPy-based algorithms (K-Prototypes, FCM).

NumPy only, so the own implementations can use it without importing a clustering
library. K-Means and K-Means++ (pure Python) do not use this module.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = ["squared_euclidean_matrix"]


def squared_euclidean_matrix(
    X: npt.NDArray[np.float64], centers: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """``(n_samples, n_centers)`` matrix of squared Euclidean distances ``||x_i - c_j||^2``.

    Computed from per-centre differences ``X - c_j`` (not the
    ``|x|^2 + |c|^2 - 2 x.c`` expansion), so a point equal to a centre gives an
    exact 0, using O(n * d) temporary memory instead of an O(n * K * d) tensor.
    """
    n_samples = X.shape[0]
    n_centers = centers.shape[0]
    out = np.empty((n_samples, n_centers), dtype=np.float64)
    for j in range(n_centers):
        diff = X - centers[j]
        out[:, j] = np.einsum("ij,ij->i", diff, diff)
    return out
