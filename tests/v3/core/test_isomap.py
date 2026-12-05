from __future__ import annotations

import unittest
import warnings

import numpy as np

from iml_project_v3.core.isomap import IsomapEmbedder
from iml_project_v3.core.pca import PCA


def _spiral(n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(1.5 * np.pi, 4.5 * np.pi, n)
    return np.column_stack([t * np.cos(t), t * np.sin(t)]), t


def _rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]))


class IsomapEmbedderTests(unittest.TestCase):
    def test_shape_and_recorded_values(self) -> None:
        X, _ = _spiral()
        embedder = IsomapEmbedder(n_components=2, n_neighbors=8)
        embedding = embedder.fit_transform(X)
        self.assertEqual(embedding.shape, (300, 2))
        self.assertGreaterEqual(embedder.execution_time_, 0.0)
        self.assertGreaterEqual(embedder.reconstruction_error_, 0.0)
        self.assertEqual(embedder.get_params(), {"n_components": 2, "n_neighbors": 8, "metric": "euclidean"})

    def test_unrolls_spiral_better_than_pca(self) -> None:
        X, t = _spiral()
        isomap_1d = IsomapEmbedder(n_components=1, n_neighbors=8).fit_transform(X)[:, 0]
        pca_1d = PCA(1).fit_transform(X)[:, 0]
        self.assertGreater(_rank_correlation(isomap_1d, t), 0.99)
        self.assertLess(_rank_correlation(pca_1d, t), 0.9)

    def test_disconnected_graph_warning_is_recorded(self) -> None:
        X = np.vstack([np.random.default_rng(0).normal(c, 0.1, (30, 2)) for c in (0.0, 100.0)])
        embedder = IsomapEmbedder(n_neighbors=3)
        embedder.fit_transform(X)
        self.assertTrue(any("connected" in w for w in embedder.warnings_))

    def test_fit_params_repr_and_initial_state(self) -> None:
        X, _ = _spiral(60)
        embedder = IsomapEmbedder(n_neighbors=8)
        self.assertIsNone(embedder.embedding_)
        self.assertIsNone(embedder.warnings_)
        self.assertIs(embedder.fit(X), embedder)
        self.assertEqual(embedder.embedding_.shape, (60, 2))
        self.assertEqual(repr(embedder), "IsomapEmbedder(n_components=2, n_neighbors=8, metric='euclidean')")

    def test_validation(self) -> None:
        for kwargs, error in [
            ({"n_components": 0}, ValueError),
            ({"n_neighbors": 0}, ValueError),
            ({"n_neighbors": 2.5}, TypeError),
            ({"n_components": True}, TypeError),
            ({"metric": ""}, ValueError),
            ({"metric": None}, TypeError),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                IsomapEmbedder(**kwargs)
        with self.assertRaises(ValueError):
            IsomapEmbedder(n_neighbors=10).fit_transform(np.zeros((5, 2)))
        with self.assertRaises(ValueError):
            IsomapEmbedder().fit_transform(np.array([[np.nan, 1.0]] * 20))

    def test_rank_deficient_1d_emits_no_runtime_warning_and_finite_error(self) -> None:
        X = np.linspace(0.0, 1.0, 30)[:, None]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            embedder = IsomapEmbedder(n_components=2, n_neighbors=5)
            embedder.fit_transform(X)
        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warnings, [])
        self.assertTrue(np.isfinite(embedder.reconstruction_error_))
        self.assertGreaterEqual(embedder.reconstruction_error_, 0.0)


if __name__ == "__main__":
    unittest.main()
