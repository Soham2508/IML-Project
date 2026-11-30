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

Usage (runnable from the project root)::

    import sys
    sys.path.insert(0, "src")

    from sklearn.datasets import make_blobs
    from iml_project_v3.core.clustering.birch import BIRCHClusterer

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

import time
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
import sklearn
from sklearn.cluster import Birch

from iml_project_v3.core.clustering.base import BaseClusterer, summarize_labels
from iml_project_v3.utils.contracts import ClusterResult
from iml_project_v3.utils.validation import (
    as_feature_matrix,
    check_bool,
    check_float,
    check_int,
)


class BIRCHClusterer(BaseClusterer):
    """Wrapper of ``sklearn.cluster.Birch`` that produces a ``ClusterResult``."""

    _fitted_attributes = ("labels_", "subcluster_centers_")

    def __init__(
        self,
        threshold: float = 0.5,
        branching_factor: int = 50,
        n_clusters: int | None = 3,
        compute_labels: bool = True,
        copy: bool = True,
    ) -> None:
        self.threshold = check_float("threshold", threshold, greater_than=0)
        self.branching_factor = check_int("branching_factor", branching_factor, min_value=2)
        self.n_clusters = (
            None if n_clusters is None else check_int("n_clusters", n_clusters, min_value=1)
        )
        self.compute_labels = check_bool("compute_labels", compute_labels)
        self.copy = check_bool("copy", copy)
        self._reset_fit_state()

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
        self._reset_fit_state()
        X_valid = as_feature_matrix(X)
        n_samples, n_features = X_valid.shape

        if self.n_clusters is not None and self.n_clusters > n_samples:
            raise ValueError(
                f"n_clusters={self.n_clusters} is greater than n_samples={n_samples}."
            )

        # With n_clusters=1 every point is in cluster 0: skip sklearn's global step,
        # which crashes when the CF-tree has a single subcluster.
        single_cluster = self.n_clusters == 1
        model = Birch(
            threshold=self.threshold,
            branching_factor=self.branching_factor,
            n_clusters=None if single_cluster else self.n_clusters,
            compute_labels=self.compute_labels and not single_cluster,
        )
        labels_source = "fit" if self.compute_labels else "predict"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            model.fit(X_valid)
            if single_cluster:
                raw_labels = np.zeros(n_samples, dtype=np.int64)
            elif self.compute_labels:
                raw_labels = model.labels_
            else:
                raw_labels = model.predict(X_valid)
            elapsed = time.perf_counter() - start

        labels = np.asarray(raw_labels, dtype=np.int64)
        if labels.shape != (n_samples,):
            raise RuntimeError(
                f"BIRCH returned labels of shape {labels.shape}; expected ({n_samples},)."
            )

        if labels.min() < 0:
            raise RuntimeError("BIRCH returned negative labels; BIRCH has no noise label.")
        summary = summarize_labels(labels)
        subcluster_centers = np.asarray(model.subcluster_centers_, dtype=np.float64)

        metadata: dict[str, Any] = {
            "parameters": self.get_params(),
            "backend": f"sklearn.cluster.Birch (scikit-learn {sklearn.__version__})",
            "requested_n_clusters": self.n_clusters,
            "n_subclusters": int(subcluster_centers.shape[0]),
            "fewer_clusters_than_requested": (
                self.n_clusters is not None and summary.n_clusters < self.n_clusters
            ),
            "labels_source": labels_source,
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "cluster_sizes": summary.cluster_sizes,
            "warnings": [str(w.message) for w in caught],
        }

        self.labels_ = labels
        self.subcluster_centers_ = subcluster_centers
        self._result = ClusterResult(
            algorithm="BIRCH",
            labels=labels.copy(),
            memberships=None,
            n_clusters=summary.n_clusters,
            n_noise=0,
            execution_time=float(elapsed),
            metadata=metadata,
        )
        return self

