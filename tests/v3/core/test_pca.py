from __future__ import annotations

import unittest

import numpy as np
from sklearn.decomposition import PCA as SklearnPCA

from iml_project_v3.core import pca as pca_module
from iml_project_v3.core.embedding import BaseEmbedder
from iml_project_v3.core.pca import PCA
from tests.v3.fixtures import imported_top_level_modules


def _correlated(n: int = 200, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 2))
    mixing = np.array([[3.0, 1.0, 0.5, 0.0], [0.0, 1.0, -0.5, 2.0]])
    return latent @ mixing + rng.normal(0, 0.1, size=(n, 4)) + 5.0


class PCATests(unittest.TestCase):
    def setUp(self) -> None:
        self.X = _correlated()

    def test_mean_and_covariance(self) -> None:
        pca = PCA().fit(self.X)
        np.testing.assert_allclose(pca.mean_, self.X.mean(axis=0))
        np.testing.assert_allclose(pca.covariance_, np.cov(self.X, rowvar=False))

    def test_eigenpairs_sorted_and_orthonormal(self) -> None:
        pca = PCA().fit(self.X)
        self.assertTrue(np.all(np.diff(pca.eigenvalues_) <= 0))
        np.testing.assert_allclose(pca.eigenvectors_.T @ pca.eigenvectors_, np.eye(4), atol=1e-10)
        for value, vector in zip(pca.eigenvalues_, pca.eigenvectors_.T):
            np.testing.assert_allclose(pca.covariance_ @ vector, value * vector, atol=1e-9)
        np.testing.assert_allclose(sorted(pca.eigenvalues_unsorted_), sorted(pca.eigenvalues_))

    def test_sign_convention(self) -> None:
        vectors = PCA().fit(self.X).eigenvectors_
        for column in vectors.T:
            self.assertGreater(column[np.abs(column).argmax()], 0)

    def test_matches_sklearn_up_to_sign(self) -> None:
        ours = PCA(n_components=2).fit_transform(self.X)
        theirs = SklearnPCA(n_components=2).fit_transform(self.X)
        for j in range(2):
            sign = np.sign(ours[:, j] @ theirs[:, j])
            np.testing.assert_allclose(ours[:, j], sign * theirs[:, j], atol=1e-8)
        np.testing.assert_allclose(
            PCA(2).fit(self.X).explained_variance_ratio_[:2],
            SklearnPCA(2).fit(self.X).explained_variance_ratio_,
        )

    def test_projection_matrix_shape_and_transform(self) -> None:
        pca = PCA(n_components=3).fit(self.X)
        self.assertEqual(pca.projection_matrix_.shape, (4, 3))
        np.testing.assert_allclose(
            pca.transform(self.X), (self.X - self.X.mean(axis=0)) @ pca.projection_matrix_
        )

    def test_full_reconstruction_is_exact(self) -> None:
        pca = PCA().fit(self.X)
        np.testing.assert_allclose(pca.inverse_transform(pca.transform(self.X)), self.X, atol=1e-10)
        self.assertLess(pca.reconstruction_error(self.X), 1e-20)

    def test_reconstruction_error_equals_discarded_variance(self) -> None:
        n, d = self.X.shape
        for k in range(1, d + 1):
            pca = PCA(n_components=k).fit(self.X)
            expected = pca.eigenvalues_[k:].sum() * (n - 1) / n / d
            self.assertAlmostEqual(pca.reconstruction_error(self.X), expected, places=10)

    def test_variance_threshold_picks_smallest_k(self) -> None:
        pca = PCA(n_components=0.95).fit(self.X)
        k = pca.n_components_
        self.assertGreaterEqual(pca.cumulative_variance_ratio_[k - 1], 0.95)
        if k > 1:
            self.assertLess(pca.cumulative_variance_ratio_[k - 2], 0.95)
        self.assertEqual(PCA(n_components=1.0).fit(self.X).n_components_, 4)

    def test_fit_transform_matches_fit_then_transform(self) -> None:
        np.testing.assert_array_equal(PCA(2).fit_transform(self.X), PCA(2).fit(self.X).transform(self.X))

    def test_reconstruction_error_curve_matches_explicit_reconstruction(self) -> None:
        pca = PCA().fit(self.X)
        expected = [PCA(k).fit(self.X).reconstruction_error(self.X) for k in range(1, 5)]
        np.testing.assert_allclose(pca.reconstruction_error_curve(self.X), expected, atol=1e-12)
        self.assertEqual(pca.reconstruction_error_curve(self.X)[-1], 0.0)

    def test_failed_refit_clears_previous_fit(self) -> None:
        pca = PCA(3).fit(self.X)
        with self.assertRaises(ValueError):
            pca.fit(self.X[:, :2])  # n_components=3 > 2 features
        self.assertIsNone(pca.mean_)
        self.assertIsNone(pca.projection_matrix_)
        with self.assertRaises(RuntimeError):
            pca.transform(self.X)

    def test_params_and_repr(self) -> None:
        self.assertEqual(PCA(0.9).get_params(), {"n_components": 0.9})
        self.assertEqual(repr(PCA(2)), "PCA(n_components=2)")
        self.assertIsInstance(PCA(), BaseEmbedder)
        self.assertIsNone(PCA().execution_time_)

    def test_constant_data(self) -> None:
        pca = PCA(0.9).fit(np.ones((10, 3)))
        np.testing.assert_allclose(pca.eigenvalues_, 0.0)
        self.assertEqual(pca.n_components_, 3)

    def test_validation(self) -> None:
        for kwargs, error in [
            ({"n_components": 0}, ValueError),
            ({"n_components": 1.5}, ValueError),
            ({"n_components": 0.0}, ValueError),
            ({"n_components": True}, TypeError),
            ({"n_components": "2"}, TypeError),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                PCA(**kwargs)
        with self.assertRaises(ValueError):
            PCA(5).fit(self.X)
        with self.assertRaises(ValueError):
            PCA().fit(self.X[:1])
        with self.assertRaises(ValueError):
            PCA().fit(np.array([[1.0, np.nan], [2.0, 3.0]]))
        with self.assertRaises(RuntimeError):
            PCA().transform(self.X)
        pca = PCA(2).fit(self.X)
        with self.assertRaises(ValueError):
            pca.transform(self.X[:, :3])
        with self.assertRaises(ValueError):
            pca.inverse_transform(np.zeros((3, 3)))

    def test_no_pca_library_imported(self) -> None:
        imported = imported_top_level_modules(pca_module)
        self.assertLessEqual(
            imported, {"__future__", "time", "collections", "typing", "numpy", "iml_project_v3"}
        )


if __name__ == "__main__":
    unittest.main()
