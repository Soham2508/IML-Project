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

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.manifold import Isomap

from iml_project_v3.core.embedding import BaseEmbedder
from iml_project_v3.utils.timing import timed_with_warnings
from iml_project_v3.utils.validation import check_int, check_non_empty_str

__all__ = ["IsomapEmbedder"]


class IsomapEmbedder(BaseEmbedder):
    _fitted_attributes = ("embedding_", "warnings_", "reconstruction_error_", "execution_time_")

    def __init__(
        self, n_components: int = 2, n_neighbors: int = 10, metric: str = "euclidean"
    ) -> None:
        self.n_components = check_int("n_components", n_components, min_value=1)
        self.n_neighbors = check_int("n_neighbors", n_neighbors, min_value=1)
        self.metric = check_non_empty_str("metric", metric)
        self._reset_fit_state()

    def get_params(self) -> dict[str, Any]:
        return {
            "n_components": self.n_components,
            "n_neighbors": self.n_neighbors,
            "metric": self.metric,
        }

    def _fit(
        self, X: npt.NDArray[np.float64], *, return_embedding: bool
    ) -> npt.NDArray[np.float64] | None:
        if self.n_neighbors >= X.shape[0]:
            raise ValueError(
                f"n_neighbors={self.n_neighbors} must be smaller than n_samples={X.shape[0]}."
            )
        model = Isomap(
            n_components=self.n_components, n_neighbors=self.n_neighbors, metric=self.metric
        )
        with timed_with_warnings() as timed:
            embedding = model.fit_transform(X)
        with warnings.catch_warnings(record=True) as rec_warnings:
            warnings.simplefilter("always")
            recon_error = float(model.reconstruction_error())
        rec_msgs = [str(w.message) for w in rec_warnings]
        if np.isnan(recon_error) and any("invalid value encountered in sqrt" in m for m in rec_msgs):
            recon_error = 0.0
            rec_msgs = [m for m in rec_msgs if "invalid value encountered in sqrt" not in m]
        self.execution_time_ = timed.elapsed
        self.warnings_ = [*timed.warnings, *rec_msgs]
        self.reconstruction_error_ = recon_error
        self.embedding_ = np.asarray(embedding, dtype=np.float64)
        return self.embedding_.copy() if return_embedding else None

    def fit(self, X: npt.ArrayLike) -> IsomapEmbedder:
        super().fit(X)
        return self
