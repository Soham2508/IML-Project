"""Principal Component Analysis implemented from scratch (assignment section 1.2.1, task 1).

No PCA implementation from scikit-learn or any other library is used. NumPy
provides the matrix algebra and the eigendecomposition, as the assignment
asks ("Use numpy library").

Steps (numbering of the assignment):

3. ``mean_``: the d-dimensional mean vector of the whole data set.
4. ``covariance_``: the d x d sample covariance matrix
   ``(X - mean)^T (X - mean) / (n - 1)``.
5. Eigenvalues and eigenvectors of the covariance matrix with
   ``numpy.linalg.eigh`` (the matrix is symmetric, so they are real and the
   eigenvectors orthonormal), kept in the order NumPy returns them
   (``eigenvalues_unsorted_``, ``eigenvectors_unsorted_``).
6. Sorted by decreasing eigenvalue; the first k eigenvectors form the d x k
   matrix ``projection_matrix_`` (one eigenvector per column).
7. ``transform``: ``(X - mean) @ projection_matrix_``.
9. ``inverse_transform``: ``Z @ projection_matrix_^T + mean``;
   ``reconstruction_error`` reports the mean squared error.

Choosing k: ``n_components`` is an int (keep k components), a float in (0, 1]
(the smallest k whose cumulative explained variance reaches it) or ``None``
(all d components).

An eigenvector's sign is arbitrary; each one is flipped so that its largest
absolute entry is positive, which makes the output reproducible.

With one-hot encoded categorical attributes, reconstructed values are not 0/1
indicators any more (e.g. 0.37 for "chest=4"); they can be read as a
continuous score and rounded or arg-maxed per attribute, but they are not
observed categories. The reconstruction error is still well defined.

The console report of steps 3-6 is ``experiments.dimensionality.format_pca_report``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import numpy.typing as npt

from iml_project_v3.core.embedding import BaseEmbedder
from iml_project_v3.utils.validation import as_feature_matrix, check_float, check_int

__all__ = ["PCA"]


def _check_n_components(n_components: Any) -> int | float | None:
    if n_components is None:
        return None
    if isinstance(n_components, (bool, np.bool_)) or not isinstance(
        n_components, (int, float, np.integer, np.floating)
    ):
        raise TypeError("n_components must be an int, a float in (0, 1] or None.")
    if isinstance(n_components, (int, np.integer)):
        return check_int("n_components", n_components, min_value=1)
    return check_float("A float n_components", n_components, greater_than=0.0, at_most=1.0)


class PCA(BaseEmbedder):
    """PCA by eigendecomposition of the covariance matrix."""

    _fitted_attributes = (
        "mean_",
        "covariance_",
        "eigenvalues_unsorted_",
        "eigenvectors_unsorted_",
        "eigenvalues_",
        "eigenvectors_",
        "explained_variance_ratio_",
        "cumulative_variance_ratio_",
        "n_components_",
        "projection_matrix_",
        "n_features_",
        "execution_time_",
    )

    def __init__(self, n_components: int | float | None = None) -> None:
        self.n_components = _check_n_components(n_components)
        self._reset_fit_state()

    def get_params(self) -> dict[str, Any]:
        return {"n_components": self.n_components}

    def _check_fitted(self) -> None:
        if self.mean_ is None:
            raise RuntimeError("PCA is not fitted; call fit() first.")

    def _fit(
        self, X: npt.NDArray[np.float64], *, return_embedding: bool
    ) -> npt.NDArray[np.float64] | None:
        n, d = X.shape
        if n < 2:
            raise ValueError("PCA needs at least 2 samples to estimate a covariance matrix.")
        if isinstance(self.n_components, int) and self.n_components > d:
            raise ValueError(f"n_components={self.n_components} exceeds n_features={d}.")

        start = time.perf_counter()
        mean = X.mean(axis=0)
        centered = X - mean
        covariance = centered.T @ centered / (n - 1)

        values, vectors = np.linalg.eigh(covariance)
        values = np.clip(values, 0.0, None)  # round-off can give tiny negatives
        signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(d)])
        vectors = vectors * np.where(signs == 0, 1.0, signs)

        order = np.argsort(values)[::-1]
        eigenvalues = values[order]
        total = eigenvalues.sum()
        explained = eigenvalues / total if total > 0 else np.zeros(d)
        cumulative = np.cumsum(explained)

        if self.n_components is None:
            k = d
        elif isinstance(self.n_components, int):
            k = self.n_components
        else:
            reached = cumulative >= self.n_components - 1e-12
            k = int(np.argmax(reached)) + 1 if reached.any() else d

        self.mean_ = mean
        self.covariance_ = covariance
        self.eigenvalues_unsorted_ = values.copy()
        self.eigenvectors_unsorted_ = vectors.copy()
        self.eigenvalues_ = eigenvalues
        self.eigenvectors_ = vectors[:, order]
        self.explained_variance_ratio_ = explained
        self.cumulative_variance_ratio_ = cumulative
        self.n_components_ = k
        self.projection_matrix_ = self.eigenvectors_[:, :k].copy()
        self.n_features_ = d
        self.execution_time_ = time.perf_counter() - start
        return centered @ self.projection_matrix_ if return_embedding else None

    def fit(self, X: npt.ArrayLike) -> PCA:
        super().fit(X)
        return self

    def transform(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        self._check_fitted()
        X_arr = as_feature_matrix(X, exact_cols=self.n_features_)
        return (X_arr - self.mean_) @ self.projection_matrix_

    def inverse_transform(self, Z: npt.ArrayLike) -> npt.NDArray[np.float64]:
        self._check_fitted()
        Z_arr = as_feature_matrix(Z, "Z", exact_cols=self.n_components_)
        return Z_arr @ self.projection_matrix_.T + self.mean_

    def reconstruction_error(self, X: npt.ArrayLike) -> float:
        """Mean squared error between ``X`` and its reconstruction from k components."""
        X_arr = as_feature_matrix(X)
        return float(np.mean((X_arr - self.inverse_transform(self.transform(X_arr))) ** 2))

    def project(self, X: npt.ArrayLike, n_components: int) -> npt.NDArray[np.float64]:
        """``X`` on the first ``n_components`` principal components (any k, e.g. 2 for plots)."""
        self._check_fitted()
        k = check_int("n_components", n_components, min_value=1, max_value=self.n_features_)
        X_arr = as_feature_matrix(X, exact_cols=self.n_features_)
        return (X_arr - self.mean_) @ self.eigenvectors_[:, :k]

    def reconstruction_error_curve(self, X: npt.ArrayLike) -> list[float]:
        """Reconstruction MSE of ``X`` with k = 1, ..., n_features components.

        The eigenvectors form an orthonormal basis, so the squared residual with
        k components is the sum of the squared scores on components k+1..d: one
        projection and a reverse cumulative sum give every k at once.
        """
        self._check_fitted()
        centered = as_feature_matrix(X, exact_cols=self.n_features_) - self.mean_
        scores = centered @ self.eigenvectors_
        per_component = np.einsum("ij,ij->j", scores, scores)
        discarded = np.cumsum(per_component[::-1])[::-1]  # discarded[k] = sum_{j >= k}
        return [
            float(discarded[k]) / centered.size if k < self.n_features_ else 0.0
            for k in range(1, self.n_features_ + 1)
        ]
