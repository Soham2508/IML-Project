"""Common interface of every clusterer: ``fit`` → ``ClusterResult``.

Subclasses implement ``get_params`` and ``fit``; ``fit`` calls
``_reset_fit_state`` first and ends with ``_build_result``, which sets
``labels_`` and the ``ClusterResult`` (with the metadata keys every algorithm
shares). Everything else (``fit_predict``, ``get_result``, ``__repr__``) is shared.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from iml_project_v3.utils.contracts import ClusterResult
from iml_project_v3.utils.labels import LabelSummary, summarize_labels
from iml_project_v3.utils.validation import check_n_clusters_for_samples

__all__ = ["BaseClusterer", "LabelSummary", "summarize_labels"]


class BaseClusterer(ABC):
    """Shared lifecycle of the clusterers (scikit-learn-like ``fit`` / ``fit_predict``)."""

    #: Attributes ending in ``_`` that ``fit`` sets; cleared before every fit.
    _fitted_attributes: ClassVar[tuple[str, ...]] = ("labels_",)

    labels_: npt.NDArray[np.int64] | None
    _result: ClusterResult | None

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """The constructor parameters as a plain dict."""

    @abstractmethod
    def fit(self, X: npt.NDArray[np.float64]) -> BaseClusterer:
        """Cluster ``X`` and store a ``ClusterResult``."""

    def _reset_fit_state(self) -> None:
        self._result = None
        for name in self._fitted_attributes:
            setattr(self, name, None)

    @staticmethod
    def _validate_cluster_count(n_clusters: int | None, n_samples: int) -> None:
        """``ValueError`` if ``n_clusters`` (when given) exceeds ``n_samples``."""
        if n_clusters is not None:
            check_n_clusters_for_samples(n_clusters, n_samples)

    def _build_result(
        self,
        algorithm: str,
        labels: npt.NDArray[np.int64],
        *,
        n_features: int,
        backend: str,
        execution_time: float,
        warnings: Sequence[str],
        metadata: dict[str, Any],
        memberships: npt.NDArray[np.float64] | None = None,
        summary: LabelSummary | None = None,
    ) -> ClusterResult:
        """Store ``labels_`` and the ``ClusterResult`` of this fit and return it.

        The shared metadata keys (``parameters``, ``backend``, ``n_samples``,
        ``n_features``, ``cluster_sizes``, ``warnings``) are added here;
        ``metadata`` holds only the algorithm-specific keys.
        """
        summary = summary if summary is not None else summarize_labels(labels)
        self.labels_ = labels
        self._result = ClusterResult(
            algorithm=algorithm,
            labels=labels.copy(),
            memberships=None if memberships is None else memberships.copy(),
            n_clusters=summary.n_clusters,
            n_noise=summary.n_noise,
            execution_time=float(execution_time),
            metadata={
                "parameters": self.get_params(),
                "backend": backend,
                "n_samples": int(labels.shape[0]),
                "n_features": int(n_features),
                "cluster_sizes": summary.cluster_sizes,
                "warnings": list(warnings),
                **metadata,
            },
        )
        return self._result

    def fit_predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        """Fit on ``X`` and return int64 labels of shape ``(n_samples,)`` (noise is -1)."""
        self.fit(X)
        if self.labels_ is None:
            raise RuntimeError(f"{type(self).__name__}.fit finished without producing labels.")
        return self.labels_.copy()

    def get_result(self) -> ClusterResult:
        """A copy of the last fit's ``ClusterResult``; ``RuntimeError`` before ``fit``."""
        if self._result is None:
            raise RuntimeError(
                f"{type(self).__name__} is not fitted; call fit() or fit_predict() first."
            )
        return copy.deepcopy(self._result)

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({params})"
