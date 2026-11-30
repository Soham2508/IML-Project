from __future__ import annotations

import ast
import inspect
import unittest
from itertools import pairwise
from pathlib import Path

import numpy as np

from iml_project_v3.core.clustering import kprototypes as kproto_module
from iml_project_v3.core.clustering.kmeans import KMeansClusterer
from iml_project_v3.core.clustering.kprototypes import (
    KPrototypesClusterer,
    cost_curve,
    kprototypes_dissimilarity,
)
from iml_project_v3.utils.contracts import ClusterResult


def _mixed_groups(n_per_group: int = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two numeric columns and two categorical columns; three groups that differ in both."""
    rng = np.random.default_rng(seed)
    blocks = []
    for g, center in enumerate([0.0, 5.0, 10.0]):
        num = rng.normal(center, 0.4, size=(n_per_group, 2))
        cat_a = np.where(rng.random(n_per_group) < 0.9, g, (g + 1) % 3)
        cat_b = np.full(n_per_group, 10 * g)
        blocks.append(np.column_stack([num[:, 0], cat_a, num[:, 1], cat_b]))
    X = np.vstack(blocks).astype(np.float64)
    return X, np.repeat(np.arange(3), n_per_group)


CAT = [1, 3]


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


class DissimilarityTests(unittest.TestCase):
    def test_hand_calculated(self) -> None:
        X_num = np.array([[0.0, 0.0], [1.0, 2.0]])
        X_cat = np.array([[1, 2], [1, 3]])
        P_num = np.array([[1.0, 1.0]])
        P_cat = np.array([[1, 3]])
        d = kprototypes_dissimilarity(X_num, X_cat, P_num, P_cat, gamma=0.5)
        # Row 0: (1 + 1) + 0.5 * 1 mismatch; row 1: (0 + 1) + 0.5 * 0.
        np.testing.assert_allclose(d, [[2.5], [1.0]])


class KPrototypesClustererTests(unittest.TestCase):
    def setUp(self) -> None:
        self.X, self.groups = _mixed_groups()

    def _assert_fixed_point(self, model: KPrototypesClusterer, X: np.ndarray) -> None:
        """Prototypes are the means/modes of their clusters and each object is at its nearest one."""
        labels, protos = model.labels_, model.cluster_prototypes_
        cat = model.get_result().metadata["categorical_features"]
        num = model.get_result().metadata["numeric_features"]
        for k in np.unique(labels):
            members = X[labels == k]
            np.testing.assert_allclose(protos[k, num], members[:, num].mean(axis=0))
            for j in cat:
                values, counts = np.unique(members[:, j], return_counts=True)
                self.assertEqual(counts[values == protos[k, j]][0], counts.max())
        d = kprototypes_dissimilarity(
            X[:, num], X[:, cat], protos[:, num], protos[:, cat], model.gamma_
        )
        own = d[np.arange(len(labels)), labels]
        self.assertTrue(np.all(own <= d.min(axis=1) + 1e-9))
        self.assertAlmostEqual(own.sum(), model.cost_, places=6)

    def test_recovers_mixed_groups(self) -> None:
        for seed in range(5):
            labels = KPrototypesClusterer(3, CAT, random_state=seed).fit_predict(self.X)
            self.assertTrue(_same_partition(labels, self.groups))

    def test_fixed_point_on_random_mixed_data(self) -> None:
        rng = np.random.default_rng(1)
        X = np.column_stack(
            [rng.random(300), rng.integers(0, 4, 300), rng.random(300), rng.integers(0, 3, 300)]
        ).astype(np.float64)
        for seed in range(5):
            model = KPrototypesClusterer(4, CAT, random_state=seed).fit(X)
            self._assert_fixed_point(model, X)

    def test_cost_history_never_increases(self) -> None:
        rng = np.random.default_rng(2)
        X = np.column_stack([rng.random(400), rng.integers(0, 5, 400)]).astype(np.float64)
        for seed in range(5):
            meta = KPrototypesClusterer(5, [1], random_state=seed).fit(X).get_result().metadata
            for before, after in pairwise(meta["cost_history"]):
                self.assertLessEqual(after, before + 1e-9)
            self.assertTrue(meta["converged"])
            self.assertAlmostEqual(meta["cost"], meta["cost_numeric"] + meta["cost_categorical"])

    def test_result_contract_and_metadata(self) -> None:
        result = KPrototypesClusterer(3, CAT, random_state=0).fit(self.X).get_result()
        self.assertIsInstance(result, ClusterResult)
        self.assertEqual(result.algorithm, "KPrototypes")
        self.assertEqual(result.labels.dtype, np.int64)
        self.assertEqual(result.labels.shape, (len(self.X),))
        self.assertIsNone(result.memberships)
        self.assertEqual(result.n_noise, 0)
        self.assertEqual(result.n_clusters, 3)
        self.assertIsInstance(result.execution_time, float)
        meta = result.metadata
        self.assertEqual(meta["numeric_features"], [0, 2])
        self.assertEqual(meta["categorical_features"], [1, 3])
        self.assertEqual(sum(meta["cluster_sizes"].values()), len(self.X))
        self.assertEqual(meta["random_state_used"], 0)
        self.assertEqual(np.array(meta["cluster_prototypes"]).shape, (3, 4))

    def test_default_gamma_is_mean_numeric_std(self) -> None:
        model = KPrototypesClusterer(3, CAT, random_state=0).fit(self.X)
        expected = float(self.X[:, [0, 2]].std(axis=0).mean())
        self.assertAlmostEqual(model.gamma_, expected)
        self.assertIn("standard deviation", model.get_result().metadata["gamma_rule"])

    def test_gamma_controls_numeric_vs_categorical_weight(self) -> None:
        # Numeric column splits rows 0-49 / 50-99; categorical column splits even / odd rows.
        rng = np.random.default_rng(4)
        numeric_group = np.repeat([0, 1], 50)
        categorical_group = np.tile([0, 1], 50)
        X = np.column_stack(
            [numeric_group + rng.normal(0, 0.05, 100), categorical_group]
        ).astype(np.float64)
        numeric_only = KPrototypesClusterer(2, [1], gamma=0.0, random_state=0).fit_predict(X)
        self.assertTrue(_same_partition(numeric_only, numeric_group))
        categorical_heavy = KPrototypesClusterer(2, [1], gamma=100.0, random_state=0).fit_predict(X)
        self.assertTrue(_same_partition(categorical_heavy, categorical_group))

    def test_numeric_only_matches_kmeans_partition(self) -> None:
        rng = np.random.default_rng(0)
        centers = np.array([[0.0, 0.0], [10.0, 10.0], [-10.0, 10.0]])
        X = np.vstack([rng.normal(c, 0.5, size=(80, 2)) for c in centers])
        labels = KPrototypesClusterer(3, random_state=0).fit_predict(X)
        kmeans = KMeansClusterer(3, random_state=0).fit_predict(X)
        self.assertTrue(_same_partition(labels, kmeans))

    def test_categorical_only_is_kmodes(self) -> None:
        X = np.array([[0, 0, 0]] * 20 + [[1, 1, 1]] * 20 + [[2, 2, 2]] * 20, dtype=np.float64)
        X[::7, 0] = 1  # some noise in the first attribute
        model = KPrototypesClusterer(3, [0, 1, 2], random_state=0).fit(X)
        self.assertTrue(_same_partition(model.labels_, np.repeat(np.arange(3), 20)))
        self.assertEqual(model.gamma_, 1.0)
        self.assertIn("k-modes", model.get_result().metadata["gamma_rule"])
        self._assert_fixed_point(model, X)

    def test_prototypes_use_original_category_codes(self) -> None:
        X = np.array(
            [[0.0, 7.0]] * 10 + [[0.1, 7.0]] * 5 + [[5.0, 42.5]] * 10 + [[5.1, 42.5]] * 5
        )
        model = KPrototypesClusterer(2, [1], random_state=0).fit(X)
        self.assertEqual(set(model.cluster_prototypes_[:, 1]), {7.0, 42.5})

    def test_deterministic_and_n_init_keeps_lowest_cost(self) -> None:
        rng = np.random.default_rng(5)
        X = np.column_stack([rng.random(200), rng.integers(0, 4, 200)]).astype(np.float64)
        a = KPrototypesClusterer(4, [1], random_state=3).fit(X)
        b = KPrototypesClusterer(4, [1], random_state=3).fit(X)
        np.testing.assert_array_equal(a.labels_, b.labels_)
        meta = KPrototypesClusterer(4, [1], n_init=5, random_state=3).fit(X).get_result().metadata
        self.assertEqual(meta["n_runs"], 5)
        self.assertEqual(meta["cost"], min(meta["run_costs"]))

    def test_does_not_mutate_input(self) -> None:
        X = self.X.copy()
        KPrototypesClusterer(3, CAT, random_state=0).fit(X)
        np.testing.assert_array_equal(X, self.X)

    def test_no_empty_clusters_with_duplicates(self) -> None:
        X = np.array([[0.0, 1.0]] * 30 + [[0.0, 2.0]] * 30 + [[1.0, 1.0]] * 30)
        for seed in range(10):
            result = KPrototypesClusterer(3, [1], random_state=seed).fit(X).get_result()
            self.assertEqual(result.n_clusters, 3)

    def test_invalid_parameters(self) -> None:
        for kwargs, error in [
            ({"n_clusters": 0}, ValueError),
            ({"n_clusters": 2.0}, TypeError),
            ({"categorical_features": [1, 1]}, ValueError),
            ({"categorical_features": [-1]}, ValueError),
            ({"categorical_features": "1"}, TypeError),
            ({"gamma": -0.1}, ValueError),
            ({"gamma": float("nan")}, ValueError),
            ({"gamma": True}, TypeError),
            ({"n_init": 0}, ValueError),
            ({"max_iter": 0}, ValueError),
            ({"random_state": -1}, ValueError),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                KPrototypesClusterer(**kwargs)

    def test_invalid_data(self) -> None:
        with self.assertRaises(ValueError):
            KPrototypesClusterer(2, [5]).fit(self.X)  # index out of range
        with self.assertRaises(ValueError):
            KPrototypesClusterer(500).fit(self.X)  # K > n
        with self.assertRaises(ValueError):
            KPrototypesClusterer(3).fit(np.array([[1.0, 2.0]] * 10 + [[3.0, 4.0]] * 10))
        X_nan = self.X.copy()
        X_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            KPrototypesClusterer(3, CAT).fit(X_nan)
        with self.assertRaises(RuntimeError):
            KPrototypesClusterer().get_result()

    def test_get_params_round_trip_and_repr(self) -> None:
        model = KPrototypesClusterer(4, [3, 1], gamma=0.5, random_state=2)
        self.assertEqual(model.get_params()["categorical_features"], [1, 3])
        self.assertEqual(KPrototypesClusterer(**model.get_params()).get_params(), model.get_params())
        self.assertTrue(repr(model).startswith("KPrototypesClusterer(n_clusters=4"))

    def test_module_imports_only_numpy_and_stdlib(self) -> None:
        tree = ast.parse(Path(inspect.getfile(kproto_module)).read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        allowed = {
            "__future__", "copy", "math", "secrets", "time", "collections", "dataclasses",
            "typing", "numpy", "iml_project_v3",
        }
        self.assertLessEqual(imported, allowed)


class CostCurveTests(unittest.TestCase):
    def test_shapes_and_values(self) -> None:
        X, _ = _mixed_groups(n_per_group=30)
        curve = cost_curve(X, k_values=[1, 2, 3, 4], seeds=[0, 1], categorical_features=CAT)
        self.assertEqual(curve["k_values"], [1, 2, 3, 4])
        self.assertEqual(len(curve["cost_mean"]), 4)
        self.assertTrue(all(len(row) == 2 for row in curve["cost_per_seed"]))
        self.assertGreater(curve["cost_mean"][0], curve["cost_mean"][2])
        expected = KPrototypesClusterer(3, CAT, random_state=1).fit(X).cost_
        self.assertEqual(curve["cost_per_seed"][2][1], expected)

    def test_rejects_bad_inputs(self) -> None:
        X, _ = _mixed_groups(n_per_group=10)
        with self.assertRaises(ValueError):
            cost_curve(X, k_values=[], seeds=[0])
        with self.assertRaises(TypeError):
            cost_curve(X, k_values="3", seeds=[0])


if __name__ == "__main__":
    unittest.main()
