from __future__ import annotations

import ast
import inspect
import random
import unittest
from itertools import pairwise
from pathlib import Path
from typing import ClassVar

import numpy as np

from iml_project_v3.core.clustering import kmeans_plus_plus as kpp_module
from iml_project_v3.core.clustering.kmeans import (
    KMeansClusterer,
    manhattan,
    squared_euclidean,
)
from iml_project_v3.core.clustering.kmeans import elbow_curve as forgy_elbow_curve
from iml_project_v3.core.clustering.kmeans_plus_plus import (
    KMeansPlusPlusClusterer,
    elbow_curve,
    kmeanspp_seeder,
)
from iml_project_v3.utils.contracts import ClusterResult

CENTERS = np.array([[0.0, 0.0], [10.0, 10.0], [-10.0, 10.0]])


def _three_blobs(n_per_blob: int = 100) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 0.5, size=(n_per_blob, 2)) for c in CENTERS])
    return X, np.repeat(np.arange(len(CENTERS)), n_per_blob)


def _grid_blobs(side: int = 4, n_per_blob: int = 30) -> np.ndarray:
    rng = np.random.default_rng(3)
    centers = [(10.0 * i, 10.0 * j) for i in range(side) for j in range(side)]
    return np.vstack([rng.normal(c, 0.3, size=(n_per_blob, 2)) for c in centers])


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


class _ScriptedRng:
    """Stand-in for random.Random: fixed first index and scripted uniforms."""

    def __init__(self, first: int, uniforms: list[float]) -> None:
        self.first = first
        self.uniforms = list(uniforms)

    def randrange(self, n: int) -> int:
        return self.first

    def random(self) -> float:
        return self.uniforms.pop(0)


class KMeansPlusPlusSeederTests(unittest.TestCase):
    POINTS: ClassVar[list[list[float]]] = [[0.0], [1.0], [3.0]]
    DISTINCT: ClassVar[list[tuple[float, ...]]] = [(0.0,), (1.0,), (3.0,)]

    def test_d2_sampling_hand_calculated(self) -> None:
        # First centre 0 -> weights D^2 = 0, 1, 9 (total 10).
        # u=0.05 -> threshold 0.5 -> cumulative 1 > 0.5 -> point 1.
        rng = _ScriptedRng(first=0, uniforms=[0.05])
        seeds = kmeanspp_seeder(self.POINTS, self.DISTINCT, 2, rng, squared_euclidean)
        self.assertEqual(seeds, [[0.0], [1.0]])
        # u=0.2 -> threshold 2 -> 1 <= 2, then 10 > 2 -> point 3.
        rng = _ScriptedRng(first=0, uniforms=[0.2])
        seeds = kmeanspp_seeder(self.POINTS, self.DISTINCT, 2, rng, squared_euclidean)
        self.assertEqual(seeds, [[0.0], [3.0]])

    def test_manhattan_uses_d1_weights(self) -> None:
        # Weights D = 0, 1, 3 (total 4); u=0.2 -> threshold 0.8 -> point 1
        # (D^2 weights would give threshold 2 -> point 3).
        rng = _ScriptedRng(first=0, uniforms=[0.2])
        self.assertEqual(
            kmeanspp_seeder(self.POINTS, self.DISTINCT, 2, rng, manhattan)[1], [1.0]
        )
        # u=0.3 -> threshold 1.2 -> point 3.
        rng = _ScriptedRng(first=0, uniforms=[0.3])
        self.assertEqual(
            kmeanspp_seeder(self.POINTS, self.DISTINCT, 2, rng, manhattan)[1], [3.0]
        )

    def test_empirical_probabilities_match_d2(self) -> None:
        real = random.Random(0)

        class FirstFixed:
            def randrange(self, n: int) -> int:
                return 0

            def random(self) -> float:
                return real.random()

        n_draws = 20000
        picks = [
            kmeanspp_seeder(self.POINTS, self.DISTINCT, 2, FirstFixed(), squared_euclidean)[1][0]
            for _ in range(n_draws)
        ]
        self.assertAlmostEqual(picks.count(3.0) / n_draws, 0.9, delta=0.01)
        self.assertAlmostEqual(picks.count(1.0) / n_draws, 0.1, delta=0.01)
        self.assertNotIn(0.0, picks)

    def test_seeds_are_distinct_rows_despite_duplicates(self) -> None:
        points = [[0.0, 0.0]] * 50 + [[1.0, 1.0]] * 50 + [[5.0, 5.0], [9.0, 0.0]]
        distinct = list(dict.fromkeys(tuple(p) for p in points))
        for seed in range(30):
            seeds = kmeanspp_seeder(points, distinct, 4, random.Random(seed), squared_euclidean)
            self.assertEqual(len({tuple(s) for s in seeds}), 4)
            for s in seeds:
                self.assertIn(tuple(s), distinct)

    def test_too_few_distinct_rows_raises(self) -> None:
        X = np.array([[1.0, 1.0]] * 5 + [[2.0, 2.0]] * 5)
        with self.assertRaises(ValueError):
            KMeansPlusPlusClusterer(n_clusters=3, random_state=0).fit(X)


class KMeansPlusPlusClustererTests(unittest.TestCase):
    def setUp(self) -> None:
        self.X, self.groups = _three_blobs()

    def test_recovers_separated_blobs(self) -> None:
        for seed in range(5):
            labels = KMeansPlusPlusClusterer(n_clusters=3, random_state=seed).fit_predict(self.X)
            self.assertTrue(_same_partition(labels, self.groups))

    def test_result_contract_and_metadata(self) -> None:
        result = KMeansPlusPlusClusterer(n_clusters=3, random_state=0).fit(self.X).get_result()
        self.assertIsInstance(result, ClusterResult)
        self.assertEqual(result.algorithm, "KMeans++")
        self.assertEqual(result.labels.dtype, np.int64)
        self.assertEqual(result.labels.shape, (len(self.X),))
        self.assertIsNone(result.memberships)
        self.assertEqual(result.n_noise, 0)
        self.assertEqual(result.n_clusters, 3)
        self.assertGreaterEqual(result.execution_time, 0.0)
        meta = result.metadata
        self.assertIn("k-means++", meta["init_method"])
        self.assertIn("D^2", meta["init_method"])
        self.assertEqual(meta["random_state_used"], 0)
        self.assertNotIn("init", meta["parameters"])
        self.assertTrue(meta["converged"])
        for before, after in pairwise(meta["objective_history"]):
            self.assertLessEqual(after, before + 1e-9)

    def test_manhattan_variant(self) -> None:
        result = (
            KMeansPlusPlusClusterer(n_clusters=3, metric="manhattan", random_state=0)
            .fit(self.X)
            .get_result()
        )
        self.assertEqual(result.algorithm, "KMeans++-manhattan")
        self.assertIn("D^1", result.metadata["init_method"])
        self.assertEqual(result.metadata["centroid_update"], "median")
        self.assertTrue(_same_partition(result.labels, self.groups))

    def test_deterministic_with_seed(self) -> None:
        X = _grid_blobs()
        a = KMeansPlusPlusClusterer(n_clusters=16, random_state=7).fit(X)
        b = KMeansPlusPlusClusterer(n_clusters=16, random_state=7).fit(X)
        np.testing.assert_array_equal(a.labels_, b.labels_)
        self.assertEqual(a.inertia_, b.inertia_)

    def test_only_seeding_differs_from_kmeans(self) -> None:
        # Seeding by hand and handing the centroids to K-Means gives the same run.
        points = self.X.tolist()
        distinct = list(dict.fromkeys(tuple(p) for p in points))
        init = kmeanspp_seeder(points, distinct, 3, random.Random(11), squared_euclidean)
        expected = KMeansClusterer(n_clusters=3, init=init).fit(self.X)
        actual = KMeansPlusPlusClusterer(n_clusters=3, random_state=11).fit(self.X)
        np.testing.assert_array_equal(actual.labels_, expected.labels_)
        self.assertEqual(actual.inertia_, expected.inertia_)

    def test_better_seeding_than_forgy_on_many_blobs(self) -> None:
        X = _grid_blobs()
        seeds = range(20)
        kpp = [KMeansPlusPlusClusterer(16, random_state=s).fit(X).get_result() for s in seeds]
        forgy = [KMeansClusterer(16, random_state=s).fit(X).get_result() for s in seeds]
        kpp_initial = np.mean([r.metadata["objective_history"][0] for r in kpp])
        forgy_initial = np.mean([r.metadata["objective_history"][0] for r in forgy])
        self.assertLess(kpp_initial, forgy_initial)
        self.assertLessEqual(
            np.mean([r.metadata["inertia"] for r in kpp]),
            np.mean([r.metadata["inertia"] for r in forgy]),
        )

    def test_n_init_keeps_lowest_objective(self) -> None:
        X = _grid_blobs()
        meta = KMeansPlusPlusClusterer(16, n_init=4, random_state=0).fit(X).get_result().metadata
        self.assertEqual(meta["n_runs"], 4)
        self.assertEqual(meta["inertia"], min(meta["run_objectives"]))

    def test_signature_params_and_repr(self) -> None:
        params = list(inspect.signature(KMeansPlusPlusClusterer.__init__).parameters)
        self.assertEqual(
            params, ["self", "n_clusters", "n_init", "max_iter", "metric", "random_state"]
        )
        model = KMeansPlusPlusClusterer(n_clusters=4, random_state=1)
        rebuilt = KMeansPlusPlusClusterer(**model.get_params())
        self.assertEqual(rebuilt.get_params(), model.get_params())
        self.assertTrue(repr(model).startswith("KMeansPlusPlusClusterer(n_clusters=4"))

    def test_invalid_parameters(self) -> None:
        for kwargs, error in [
            ({"n_clusters": 0}, ValueError),
            ({"n_init": 0}, ValueError),
            ({"metric": "cosine"}, ValueError),
            ({"random_state": -1}, ValueError),
            ({"n_clusters": 2.5}, TypeError),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                KMeansPlusPlusClusterer(**kwargs)

    def test_get_result_before_fit_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            KMeansPlusPlusClusterer().get_result()

    def test_kmeans_still_rejects_kmeanspp_string(self) -> None:
        with self.assertRaises(ValueError):
            KMeansClusterer(init="k-means++")

    def test_module_imports_no_third_party_library_except_numpy(self) -> None:
        tree = ast.parse(Path(inspect.getfile(kpp_module)).read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        allowed = {
            "__future__", "math", "random", "collections", "typing", "numpy", "iml_project_v3",
        }
        self.assertLessEqual(imported, allowed)


class KMeansPlusPlusElbowCurveTests(unittest.TestCase):
    def test_same_keys_as_kmeans_and_decreasing(self) -> None:
        X, _ = _three_blobs(n_per_blob=40)
        curve = elbow_curve(X, k_values=[1, 2, 3, 4], seeds=[0, 1, 2])
        self.assertEqual(
            set(curve), set(forgy_elbow_curve(X, k_values=[1], seeds=[0]))
        )
        self.assertEqual(curve["k_values"], [1, 2, 3, 4])
        self.assertTrue(all(len(row) == 3 for row in curve["objective_per_seed"]))
        means = curve["objective_mean"]
        self.assertGreater(means[0], means[2])
        self.assertGreater(means[1], means[2])

    def test_matches_individual_fits(self) -> None:
        X, _ = _three_blobs(n_per_blob=30)
        curve = elbow_curve(X, k_values=[2, 3], seeds=[4, 5])
        for row, k in zip(curve["objective_per_seed"], [2, 3]):
            expected = [KMeansPlusPlusClusterer(k, random_state=s).fit(X).inertia_ for s in [4, 5]]
            self.assertEqual(row, expected)


if __name__ == "__main__":
    unittest.main()
