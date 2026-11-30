"""Isomap embedding (assignment section 1.2.1, task 4), a thin wrapper of ``sklearn.manifold.Isomap``.

Isomap builds a k-nearest-neighbour graph, approximates geodesic distances by
shortest paths in the graph and embeds them with classical MDS, so it can
unfold non-linear structure that PCA (a linear projection) cannot.
``n_neighbors`` is its main parameter: too small and the graph splits into
disconnected components (recorded in ``warnings_``), too large and it short-cuts
the manifold and behaves like PCA.

Reference: Tenenbaum, J. B., de Silva, V., & Langford, J. C. (2000). A global
geometric framework for nonlinear dimensionality reduction. Science, 290,
2319-2323.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.manifold import Isomap


class IsomapEmbedder:
    def __init__(
        self, n_components: int = 2, n_neighbors: int = 10, metric: str = "euclidean"
    ) -> None:
        for name, value in (("n_components", n_components), ("n_neighbors", n_neighbors)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an int.")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}.")
        self.n_components = int(n_components)
        self.n_neighbors = int(n_neighbors)
        self.metric = metric
        self.embedding_: npt.NDArray[np.float64] | None = None

    def get_params(self) -> dict[str, Any]:
        return {
            "n_components": self.n_components,
            "n_neighbors": self.n_neighbors,
            "metric": self.metric,
        }

    def fit_transform(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or not np.all(np.isfinite(X_arr)):
            raise ValueError("X must be a finite 2-D numeric array.")
        if self.n_neighbors >= X_arr.shape[0]:
            raise ValueError(
                f"n_neighbors={self.n_neighbors} must be smaller than n_samples={X_arr.shape[0]}."
            )
        model = Isomap(
            n_components=self.n_components, n_neighbors=self.n_neighbors, metric=self.metric
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            embedding = model.fit_transform(X_arr)
            self.execution_time_ = time.perf_counter() - start
        self.warnings_ = [str(w.message) for w in caught]
        self.reconstruction_error_ = float(model.reconstruction_error())
        self.embedding_ = np.asarray(embedding, dtype=np.float64)
        return self.embedding_.copy()
