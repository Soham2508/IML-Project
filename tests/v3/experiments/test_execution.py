from __future__ import annotations

import json
import unittest

import pandas as pd

from iml_project_v3.experiments.execution import (
    config_id,
    config_params,
    fit_configuration,
    fit_matrix,
    normalize_error_column,
    prepare_algorithm_params,
    resolve_algorithm_seeds,
    run_algorithm,
    run_single,
    successful_runs,
)
from tests.v3.fixtures import ToyDatasetTestCase


class ExecutionTests(ToyDatasetTestCase):
    def test_config_id_ignores_seed_and_round_trips(self) -> None:
        params = {"n_clusters": 3, "metric": "manhattan", "random_state": 7}
        identifier = config_id(params)
        self.assertEqual(identifier, config_id({"metric": "manhattan", "n_clusters": 3}))
        self.assertEqual(config_params(identifier), {"metric": "manhattan", "n_clusters": 3})

    def test_fit_configuration_returns_cluster_result(self) -> None:
        result = fit_configuration(self.dataset, "kmeans", {"n_clusters": 3, "random_state": 0})
        self.assertEqual(result.n_clusters, 3)
        self.assertEqual(result.labels.shape, (self.dataset.n_samples,))

    def test_fit_matrix_views(self) -> None:
        self.assertIs(fit_matrix("kprototypes", self.dataset), self.dataset.X_mixed)
        self.assertIs(fit_matrix("kmeans", self.dataset), self.dataset.X)

    def test_run_single_row(self) -> None:
        row, result, evaluation = run_single(
            self.dataset, "kmeans++", {"n_clusters": 3, "random_state": 0}
        )
        self.assertEqual(row["algorithm"], "kmeans++")
        self.assertEqual(row["seed"], 0)
        self.assertEqual(row["param_n_clusters"], 3)
        self.assertNotIn("param_random_state", row)
        self.assertEqual(row["n_clusters"], result.n_clusters)
        self.assertAlmostEqual(row["ari"], evaluation.metrics["ari"])
        self.assertAlmostEqual(row["ari"], 1.0)  # well-separated toy groups
        self.assertIn("inertia", row)

    def test_kprototypes_row_uses_mixed_view(self) -> None:
        params = {"n_clusters": 3, "categorical_features": self.dataset.categorical_indices,
                  "random_state": 0}
        row, _, _ = run_single(self.dataset, "kprototypes", params)
        self.assertEqual(json.loads(row["param_categorical_features"]), self.dataset.categorical_indices)
        self.assertIn("gamma_used", row)

    def test_seeded_vs_deterministic_algorithms(self) -> None:
        seeded = run_algorithm(self.dataset, "kmeans", [{"n_clusters": 2}, {"n_clusters": 3}], seeds=[0, 1, 2])
        self.assertEqual(len(seeded), 6)
        self.assertEqual(sorted({r["seed"] for r in seeded}), [0, 1, 2])
        deterministic = run_algorithm(self.dataset, "birch", [{"threshold": 0.1, "n_clusters": 3}], seeds=[0, 1, 2])
        self.assertEqual(len(deterministic), 1)
        self.assertIsNone(deterministic[0]["seed"])

    def test_prepare_algorithm_params(self) -> None:
        params = {"n_clusters": 3}
        prepared = prepare_algorithm_params("kprototypes", self.dataset, params)
        self.assertEqual(prepared["categorical_features"], self.dataset.categorical_indices)
        self.assertEqual(params, {"n_clusters": 3})  # input untouched
        explicit = prepare_algorithm_params("kprototypes", self.dataset, {"categorical_features": []})
        self.assertEqual(explicit["categorical_features"], [])
        self.assertEqual(prepare_algorithm_params("kmeans", self.dataset, params), params)

    def test_resolve_algorithm_seeds(self) -> None:
        self.assertEqual(resolve_algorithm_seeds("kmeans", (0, 1)), [0, 1])
        self.assertEqual(resolve_algorithm_seeds("dbscan", (0, 1)), [None])

    def test_error_column_helpers(self) -> None:
        runs = pd.DataFrame({"x": [1, 2, 3], "error": ["", None, "boom"]})
        normalized = normalize_error_column(runs)
        self.assertEqual(normalized["error"].tolist(), ["", "", "boom"])
        self.assertEqual(successful_runs(runs)["x"].tolist(), [1, 2])
        no_column = pd.DataFrame({"x": [1]})
        self.assertEqual(normalize_error_column(no_column)["error"].tolist(), [""])
        self.assertEqual(len(successful_runs(no_column)), 1)

    def test_invalid_config_is_recorded_not_raised(self) -> None:
        rows = run_algorithm(self.dataset, "kmeans", [{"n_clusters": 1000}], seeds=[0])
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["error"])


if __name__ == "__main__":
    unittest.main()
