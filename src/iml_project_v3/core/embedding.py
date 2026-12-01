"""Common interface of the dimensionality reduction methods (PCA, Isomap).

Subclasses list their fitted attributes in ``_fitted_attributes`` and implement
``get_params`` and ``_fit``; ``fit`` / ``fit_transform`` validate ``X``, clear the
previous fit and call ``_fit``, so a failed re-fit never leaves stale results.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from iml_project_v3.utils.validation import as_feature_matrix

__all__ = ["BaseEmbedder"]


class BaseEmbedder(ABC):
    """Shared lifecycle of the embedders (scikit-learn-like ``fit`` / ``fit_transform``)."""

    #: Attributes ending in ``_`` that ``fit`` sets; ``None`` before the first fit.
    _fitted_attributes: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """The constructor parameters as a plain dict."""

    @abstractmethod
    def _fit(
        self, X: npt.NDArray[np.float64], *, return_embedding: bool
    ) -> npt.NDArray[np.float64] | None:
        """Fit on a validated matrix; return the embedding of ``X`` when ``return_embedding``."""

    def _reset_fit_state(self) -> None:
        for name in self._fitted_attributes:
            setattr(self, name, None)

    def fit(self, X: npt.ArrayLike) -> BaseEmbedder:
        """Fit on ``X`` (finite numeric, shape ``(n_samples, n_features)``)."""
        self._reset_fit_state()
        self._fit(as_feature_matrix(X), return_embedding=False)
        return self

    def fit_transform(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Fit on ``X`` and return its embedding (``X`` is validated once)."""
        self._reset_fit_state()
        embedding = self._fit(as_feature_matrix(X), return_embedding=True)
        if embedding is None:
            raise RuntimeError(f"{type(self).__name__}._fit returned no embedding.")
        return embedding

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({params})"
