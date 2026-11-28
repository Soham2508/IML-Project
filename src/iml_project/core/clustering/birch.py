"""BIRCH wrapper around ``sklearn.cluster.Birch`` returning a ``ClusterResult``.

This wrapper adds input and parameter validation, fit timing, int64 labels,
and conversion to the ``ClusterResult`` contract. The clustering itself is
scikit-learn's implementation of BIRCH (Zhang et al., 1996); it is not
reimplemented here.

Notes on scikit-learn 1.9.1 behaviour:

* ``Birch`` has no ``copy`` parameter in scikit-learn 1.9.1. The ``copy``
  argument is kept here because it is part of the team interface, and it is
  recorded in ``metadata``, but it has no effect: the wrapper always fits on
  its own float64 copy, so the caller's array is never modified either way.
* ``n_clusters`` is the *requested* number of global clusters. When it is an
  int, scikit-learn groups the CF-tree leaf subclusters with
  ``AgglomerativeClustering``. BIRCH may produce fewer clusters when the
  CF-tree has fewer leaf subclusters than requested (scikit-learn emits a
  ``ConvergenceWarning``). ``ClusterResult.n_clusters`` is always the number
  actually produced; the requested value and any warning are stored in
  ``metadata``.
* With ``n_clusters=None`` the leaf subclusters are returned as-is, so the
  number of clusters is controlled only by ``threshold``/``branching_factor``.
* With ``n_clusters=1`` scikit-learn's ``AgglomerativeClustering`` fails when
  the CF-tree has only one leaf subcluster (e.g. a large ``threshold`` or a
  single sample). In that case the wrapper builds the CF-tree with
  ``n_clusters=None, compute_labels=False`` (preserving ``subcluster_centers_``)
  and assigns all samples to cluster 0, avoiding both the crash and a redundant
  global merge step.
* With ``compute_labels=False`` scikit-learn does not label the training
  data, so labels are obtained with ``predict(X)``. In that case
  ``execution_time`` covers fit + predict instead of fit only, and
  ``metadata["labels_source"]`` is ``"predict"``. With the default
  ``compute_labels=True`` it covers the fit only (``labels_source="fit"``).

Usage (runnable from the project root once ``work3.contracts`` exists)::

    import sys
    sys.path.insert(0, "src")

    from sklearn.datasets import make_blobs
    from iml_project.core.clustering.birch import BIRCHClusterer

    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.5, random_state=0)
    birch = BIRCHClusterer(threshold=0.5, branching_factor=50, n_clusters=3)
    labels = birch.fit_predict(X)  # only X; true labels are never passed
    result = birch.get_result()  # ClusterResult, n_noise = 0
    print(result.n_clusters, result.metadata["requested_n_clusters"])

References
----------
Zhang, T., Ramakrishnan, R., & Livny, M. (1996). BIRCH: An efficient data
clustering method for very large databases. In Proceedings of the 1996 ACM
SIGMOD International Conference on Management of Data, pp. 103-114.
https://doi.org/10.1145/233269.233324

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.
Journal of Machine Learning Research, 12, 2825-2830.
"""

from __future__ import annotations

import copy as copy_module
import time
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
import sklearn
from sklearn.cluster import Birch

from iml_project.core.clustering.dbscan import (
    _validate_feature_matrix,
    _validate_int,
    _validate_positive_float,
)
from work3.contracts import ClusterResult


class BIRCHClusterer:
    """Wrapper of ``sklearn.cluster.Birch`` that produces a ``ClusterResult``."""

    def __init__(
        self,
        threshold: float = 0.5,
        branching_factor: int = 50,
        n_clusters: int | None = 3,
        compute_labels: bool = True,
        copy: bool = True,
    ) -> None:
        threshold_val = _validate_positive_float(threshold, "threshold")
        branching_factor_val = _validate_int(
            branching_factor, "branching_factor", min_value=2
        )
        n_clusters_val: int | None = None
        if n_clusters is not None:
            n_clusters_val = _validate_int(n_clusters, "n_clusters", min_value=1)

        if not isinstance(compute_labels, (bool, np.bool_)):
            raise TypeError(
                f"compute_labels must be a bool, got {type(compute_labels).__name__}."
            )
        if not isinstance(copy, (bool, np.bool_)):
            raise TypeError(f"copy must be a bool, got {type(copy).__name__}.")

        # Store as plain Python types
        self.threshold = threshold_val
        self.branching_factor = branching_factor_val
        self.n_clusters = n_clusters_val
        self.compute_labels = bool(compute_labels)
        self.copy = bool(copy)

        # "Not fitted yet" marker: fit() fills it, get_result() checks it
        self._result: ClusterResult | None = None
        self.labels_: npt.NDArray[np.int64] | None = None
        self.subcluster_centers_: npt.NDArray[np.float64] | None = None

    def get_params(self) -> dict[str, Any]:
        """Return the constructor parameters as a plain dict."""
        return {
            "threshold": self.threshold,
            "branching_factor": self.branching_factor,
            "n_clusters": self.n_clusters,
            "compute_labels": self.compute_labels,
            "copy": self.copy,
        }

    def fit(self, X: npt.NDArray[np.float64]) -> BIRCHClusterer:
        """Cluster ``X`` (finite numeric, shape ``(n_samples, n_features)``).

        Only the scikit-learn fit (plus ``predict`` when ``compute_labels`` is
        False) is timed; validation is excluded. Warnings raised by
        scikit-learn are recorded in ``metadata["warnings"]``.
        """
        self._result = None
        self.labels_ = None
        self.subcluster_centers_ = None
        X_valid = _validate_feature_matrix(X)
        n_samples, n_features = X_valid.shape

        if self.n_clusters is not None and self.n_clusters > n_samples:
            raise ValueError(
                f"n_clusters={self.n_clusters} is greater than n_samples={n_samples}."
            )

        if self.n_clusters == 1:
            # Avoid sklearn AgglomerativeClustering crashing when the CF-tree has
            # 1 subcluster, and skip the redundant global merge / predict pass.
            model = Birch(
                threshold=self.threshold,
                branching_factor=self.branching_factor,
                n_clusters=None,
                compute_labels=False,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                start = time.perf_counter()
                model.fit(X_valid)
                elapsed = time.perf_counter() - start
            raw_labels = np.zeros(n_samples, dtype=np.int64)
            labels_source = "fit" if self.compute_labels else "predict"
        else:
            model = Birch(
                threshold=self.threshold,
                branching_factor=self.branching_factor,
                n_clusters=self.n_clusters,
                compute_labels=self.compute_labels,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                start = time.perf_counter()
                model.fit(X_valid)
                if self.compute_labels:
                    raw_labels = model.labels_
                    labels_source = "fit"
                else:
                    raw_labels = model.predict(X_valid)
                    labels_source = "predict"
                elapsed = time.perf_counter() - start

        labels = np.asarray(raw_labels, dtype=np.int64)
        if labels.shape != (n_samples,):
            raise RuntimeError(
                f"BIRCH returned labels of shape {labels.shape}; expected ({n_samples},)."
            )

        cluster_ids, cluster_counts = np.unique(labels, return_counts=True)
        if cluster_ids[0] < 0:
            raise RuntimeError(
                "BIRCH returned negative labels; BIRCH has no noise label."
            )
        subcluster_centers = np.asarray(model.subcluster_centers_, dtype=np.float64)
        warning_messages = [str(w.message) for w in caught]

        metadata: dict[str, Any] = {
            "parameters": self.get_params(),
            "backend": f"sklearn.cluster.Birch (scikit-learn {sklearn.__version__})",
            "requested_n_clusters": self.n_clusters,
            "n_subclusters": int(subcluster_centers.shape[0]),
            "fewer_clusters_than_requested": (
                self.n_clusters is not None and int(cluster_ids.size) < self.n_clusters
            ),
            "labels_source": labels_source,
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "cluster_sizes": {
                int(c): int(n) for c, n in zip(cluster_ids, cluster_counts)
            },
            "warnings": warning_messages,
        }

        self.labels_ = labels
        self.subcluster_centers_ = subcluster_centers
        self._result = ClusterResult(
            algorithm="BIRCH",
            labels=labels.copy(),
            memberships=None,
            n_clusters=int(cluster_ids.size),
            n_noise=0,
            execution_time=float(elapsed),
            metadata=metadata,
        )
        return self

    def fit_predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        """Fit on ``X`` and return int64 labels of shape ``(n_samples,)``."""
        self.fit(X)
        if self.labels_ is None:
            raise RuntimeError("BIRCH fit finished without producing labels.")
        return self.labels_.copy()

    def get_result(self) -> ClusterResult:
        """Return the ``ClusterResult`` of the last fit (a copy, safe to modify).

        Raises ``RuntimeError`` if called before ``fit``/``fit_predict``.
        """
        if self._result is None:
            raise RuntimeError(
                "BIRCHClusterer is not fitted; call fit() or fit_predict() first."
            )
        return copy_module.deepcopy(self._result)

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"BIRCHClusterer({params})"
