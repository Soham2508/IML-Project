"""Common interface of every clusterer: ``fit`` → ``ClusterResult``.

Subclasses implement ``get_params`` and ``fit``; ``fit`` calls
``_reset_fit_state`` first and sets ``_result`` and the fitted attributes at the
end. Everything else (``fit_predict``, ``get_result``, ``__repr__``) is shared.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from iml_project_v3.utils.contracts import NOISE_LABEL, ClusterResult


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
