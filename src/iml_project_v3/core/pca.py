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
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from iml_project_v3.utils.validation import as_feature_matrix, check_int


class PCA:
    """PCA by eigendecomposition of the covariance matrix."""

    def __init__(self, n_components: float | None = None) -> None:
        if n_components is not None:
            if isinstance(n_components, bool) or not isinstance(
                n_components, (int, float, np.integer, np.floating)
            ):
                raise TypeError("n_components must be an int, a float in (0, 1] or None.")
            if isinstance(n_components, (int, np.integer)):
                if n_components < 1:
                    raise ValueError(f"n_components must be >= 1, got {n_components}.")
                n_components = int(n_components)
            elif not 0.0 < float(n_components) <= 1.0:
                raise ValueError(f"A float n_components must be in (0, 1], got {n_components}.")
            else:
                n_components = float(n_components)
        self.n_components = n_components
        self.mean_: npt.NDArray[np.float64] | None = None

    def _check_fitted(self) -> None:
        if self.mean_ is None:
            raise RuntimeError("PCA is not fitted; call fit() first.")

    def fit(self, X: npt.ArrayLike) -> PCA:
        X_arr = as_feature_matrix(X)
        n, d = X_arr.shape
        if n < 2:
            raise ValueError("PCA needs at least 2 samples to estimate a covariance matrix.")
        if isinstance(self.n_components, int) and self.n_components > d:
            raise ValueError(f"n_components={self.n_components} exceeds n_features={d}.")

        start = time.perf_counter()
        self.mean_ = X_arr.mean(axis=0)
        centered = X_arr - self.mean_
        self.covariance_ = centered.T @ centered / (n - 1)

        values, vectors = np.linalg.eigh(self.covariance_)
        values = np.clip(values, 0.0, None)  # round-off can give tiny negatives
        signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(d)])
        vectors = vectors * np.where(signs == 0, 1.0, signs)
        self.eigenvalues_unsorted_ = values.copy()
        self.eigenvectors_unsorted_ = vectors.copy()

        order = np.argsort(values)[::-1]
        self.eigenvalues_ = values[order]
        self.eigenvectors_ = vectors[:, order]
        total = self.eigenvalues_.sum()
        self.explained_variance_ratio_ = (
            self.eigenvalues_ / total if total > 0 else np.zeros(d)
        )
        self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)

        if self.n_components is None:
            k = d
        elif isinstance(self.n_components, int):
            k = self.n_components
        else:
            reached = self.cumulative_variance_ratio_ >= self.n_components - 1e-12
            k = int(np.argmax(reached)) + 1 if reached.any() else d
        self.n_components_ = k
        self.projection_matrix_ = self.eigenvectors_[:, :k].copy()
        self.n_features_ = d
        self.execution_time_ = time.perf_counter() - start
        return self

    def transform(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        self._check_fitted()
        X_arr = as_feature_matrix(X, exact_cols=self.n_features_)
        return (X_arr - self.mean_) @ self.projection_matrix_

    def fit_transform(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return self.fit(X).transform(X)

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
        """Reconstruction MSE of ``X`` with k = 1, ..., n_features components."""
        self._check_fitted()
        centered = as_feature_matrix(X, exact_cols=self.n_features_) - self.mean_
        errors = []
        for k in range(1, self.n_features_ + 1):
            W = self.eigenvectors_[:, :k]
            errors.append(float(np.mean((centered - centered @ W @ W.T) ** 2)))
        return errors

    def report(
        self,
        feature_names: Sequence[str] | None = None,
        precision: int = 4,
        max_features: int = 30,
    ) -> str:
        """Text for the console: mean, covariance, eigenpairs (unsorted and sorted), chosen k."""
        self._check_fitted()
        d = self.n_features_
        names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(d)]
        if len(names) != d:
            raise ValueError(f"feature_names has {len(names)} names for {d} features.")

        def fmt(a: npt.NDArray[np.float64]) -> str:
            with np.printoptions(precision=precision, suppress=True, linewidth=160, threshold=max_features**2):
                return np.array2string(a)

        lines = [
            f"PCA on {d} features",
            "",
            "Step 3 - mean vector:",
            *(f"  {name:>28s}: {value:.{precision}f}" for name, value in zip(names, self.mean_)),
            "",
            f"Step 4 - covariance matrix ({d} x {d}):",
            fmt(self.covariance_),
            "",
            "Step 5 - eigenvalues (numpy.linalg.eigh order):",
            fmt(self.eigenvalues_unsorted_),
            "Step 5 - eigenvectors (columns, same order):",
            fmt(self.eigenvectors_unsorted_),
            "",
            "Step 6 - eigenvalues sorted by decreasing value:",
            fmt(self.eigenvalues_),
            "Step 6 - explained variance ratio / cumulative:",
            fmt(self.explained_variance_ratio_),
            fmt(self.cumulative_variance_ratio_),
            "Step 6 - sorted eigenvectors (columns):",
            fmt(self.eigenvectors_),
            "",
            (
                f"Chosen k = {self.n_components_} (n_components={self.n_components!r}); "
                f"retained variance = {self.cumulative_variance_ratio_[self.n_components_ - 1]:.{precision}f}"
            ),
            f"Projection matrix W ({d} x {self.n_components_}):",
            fmt(self.projection_matrix_),
        ]
        return "\n".join(lines)
