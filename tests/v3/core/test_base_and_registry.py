from __future__ import annotations

import unittest

import numpy as np

from iml_project_v3.core.clustering.base import BaseClusterer, summarize_labels
from iml_project_v3.core.clustering.registry import (
    ALGORITHM_SPECS,
    ALGORITHMS,
    DISPLAY_NAMES,
    SEEDED_ALGORITHMS,
    build_clusterer,
    get_spec,
)
from iml_project_v3.utils.contracts import ClusterResult

X = np.vstack([np.random.default_rng(0).normal(c, 0.2, (20, 2)) for c in (0.0, 5.0)])
PARAMS = {
    "dbscan": {"eps": 1.0, "min_samples": 3},
    "birch": {"threshold": 0.5, "n_clusters": 2},
    "kmeans": {"n_clusters": 2, "random_state": 0},
    "kmeans++": {"n_clusters": 2, "random_state": 0},
    "kprototypes": {"n_clusters": 2, "random_state": 0},
    "fcm": {"n_clusters": 2, "random_state": 0},
}


class SummarizeLabelsTests(unittest.TestCase):
    def test_counts_clusters_and_noise(self) -> None:
        summary = summarize_labels(np.array([-1, 0, 0, 2, -1, 2, 2]))
        self.assertEqual(summary.n_clusters, 2)
        self.assertEqual(summary.n_noise, 2)
        self.assertEqual(summary.cluster_sizes, {0: 2, 2: 3})

    def test_no_noise(self) -> None:
        summary = summarize_labels(np.array([1, 1, 0]))
        self.assertEqual((summary.n_clusters, summary.n_noise), (2, 0))


class SharedLifecycleTests(unittest.TestCase):
    """Every registered algorithm follows the BaseClusterer contract."""

    def test_every_algorithm(self) -> None:
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                model = build_clusterer(algorithm, PARAMS[algorithm])
                self.assertIsInstance(model, BaseClusterer)
                with self.assertRaises(RuntimeError):
                    model.get_result()
                self.assertTrue(repr(model).startswith(f"{type(model).__name__}("))

                labels = model.fit_predict(X)
                self.assertEqual(labels.dtype, np.int64)
                self.assertEqual(labels.shape, (X.shape[0],))
                labels[:] = 99  # the returned array is a copy
                self.assertNotEqual(int(model.labels_[0]), 99)

                result = model.get_result()
                self.assertIsInstance(result, ClusterResult)
                self.assertEqual(result.n_clusters, 2)
                result.labels[:] = 99  # get_result returns a deep copy
                self.assertNotEqual(int(model.get_result().labels[0]), 99)
                self.assertEqual(
                    result.metadata["cluster_sizes"], summarize_labels(model.labels_).cluster_sizes
                )

    def test_refit_resets_state(self) -> None:
        model = build_clusterer("kmeans", PARAMS["kmeans"]).fit(X)
        with self.assertRaises(ValueError):
            model.fit(np.array([[np.nan, 0.0]]))
        with self.assertRaises(RuntimeError):
            model.get_result()
        self.assertIsNone(model.labels_)
        self.assertIsNone(model.cluster_centers_)


class RegistryTests(unittest.TestCase):
    def test_catalogue(self) -> None:
        self.assertEqual(
            ALGORITHMS, ("dbscan", "birch", "kmeans", "kmeans++", "kprototypes", "fcm")
        )
        self.assertEqual(SEEDED_ALGORITHMS, {"kmeans", "kmeans++", "kprototypes", "fcm"})
        self.assertEqual(DISPLAY_NAMES["fcm"], "Fuzzy C-Means")
        self.assertEqual(
            [k for k, spec in ALGORITHM_SPECS.items() if spec.uses_mixed_data], ["kprototypes"]
        )

    def test_reported_metadata_exists_in_results(self) -> None:
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                metadata = build_clusterer(algorithm, PARAMS[algorithm]).fit(X).get_result().metadata
                for key in get_spec(algorithm).reported_metadata:
                    self.assertIn(key, metadata)

    def test_unknown_algorithm(self) -> None:
        with self.assertRaises(ValueError):
            get_spec("spectral")
        with self.assertRaises(ValueError):
            build_clusterer("spectral", {})


if __name__ == "__main__":
    unittest.main()
