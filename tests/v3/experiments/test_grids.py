from __future__ import annotations

import unittest

from iml_project_v3.core.clustering.dbscan import compatible_algorithms
from iml_project_v3.core.clustering.registry import ALGORITHMS, build_clusterer
from iml_project_v3.experiments.grids import default_grid
from tests.v3.fixtures import ToyDatasetTestCase


class GridTests(ToyDatasetTestCase):

    def test_every_config_builds_a_clusterer(self) -> None:
        for algorithm in ALGORITHMS:
            for quick in (True, False):
                grid = default_grid(algorithm, self.dataset, quick=quick)
                self.assertTrue(grid, algorithm)
                for params in grid:
                    build_clusterer(algorithm, params)

    def test_quick_grids_are_smaller(self) -> None:
        for algorithm in ALGORITHMS:
            self.assertLess(
                len(default_grid(algorithm, self.dataset, quick=True)),
                len(default_grid(algorithm, self.dataset)),
            )

    def test_dbscan_grid(self) -> None:
        grid = default_grid("dbscan", self.dataset)
        self.assertTrue(all(p["eps"] > 0 for p in grid))
        self.assertTrue(all(p["algorithm"] in compatible_algorithms(p["metric"]) for p in grid))
        self.assertGreaterEqual(len({p["metric"] for p in grid}), 2)
        self.assertEqual({p["algorithm"] for p in grid}, {"auto", "ball_tree", "kd_tree", "brute"})

    def test_k_grids_and_kprototypes_categoricals(self) -> None:
        ks = {p["n_clusters"] for p in default_grid("kmeans", self.dataset)}
        self.assertEqual(ks, set(range(2, 11)))
        for params in default_grid("kprototypes", self.dataset):
            self.assertEqual(params["categorical_features"], self.dataset.categorical_indices)
        fcm = default_grid("fcm", self.dataset)
        self.assertEqual({p["m"] for p in fcm}, {1.5, 2.0, 2.5, 3.0})
        self.assertEqual({p["stop_criterion"] for p in fcm}, {"centers", "memberships", "objective"})
        self.assertEqual({p["tol"] for p in fcm}, {1e-3, 1e-5, 1e-7})
        self.assertEqual(len(fcm), len({tuple(sorted(p.items())) for p in fcm}))
        birch = default_grid("birch", self.dataset)
        self.assertIn(None, {p["n_clusters"] for p in birch})
        self.assertGreater(len({p["threshold"] for p in birch}), 1)
        self.assertGreater(len({p["branching_factor"] for p in birch}), 1)

    def test_unknown_algorithm(self) -> None:
        with self.assertRaises(ValueError):
            default_grid("spectral", self.dataset)


if __name__ == "__main__":
    unittest.main()
