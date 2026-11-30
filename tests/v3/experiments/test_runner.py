from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from iml_project_v3.experiments.runner import (
    analysis_tables,
    config_id,
    fit_matrix,
    get_next_experiment_dir,
    run_algorithm,
    run_clustering_experiments,
    run_scalability,
    run_single,
    select_best,
    summarize,
)
from iml_project_v3.utils.preprocessing import prepare_dataset
from tests.v3.fixtures import write_toy_dataset


def _summary_row(algorithm: str, config: dict, **metrics: float) -> dict:
    row = {"dataset": "d", "algorithm": algorithm, "config_id": config_id(config),
           "n_clusters_mean": 3.0, "noise_fraction_mean": 0.0, "execution_time_mean": 1.0,
           "silhouette_mean": 0.5, "davies_bouldin_mean": 1.0, "calinski_harabasz_mean": 10.0,
           "ari_mean": 0.0}
    row.update(metrics)
    return row


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = write_toy_dataset(Path(cls._tmp.name))
        cls.dataset = prepare_dataset("toy", str(cls.root))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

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

    def test_invalid_config_is_recorded_not_raised(self) -> None:
        rows = run_algorithm(self.dataset, "kmeans", [{"n_clusters": 1000}], seeds=[0])
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["error"])

    def test_summarize_mean_and_population_std(self) -> None:
        rows = run_algorithm(self.dataset, "kmeans", [{"n_clusters": 3}], seeds=[0, 1, 2, 3])
        runs = pd.DataFrame(rows)
        summary = summarize(runs)
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary["n_runs"].iloc[0], 4)
        self.assertAlmostEqual(summary["inertia_mean"].iloc[0], runs["inertia"].mean())
        self.assertAlmostEqual(summary["inertia_std"].iloc[0], runs["inertia"].std(ddof=0))

    def test_select_best_ignores_external_metrics(self) -> None:
        summary = pd.DataFrame([
            _summary_row("kmeans", {"n_clusters": 2}, silhouette_mean=0.7, ari_mean=0.1),
            _summary_row("kmeans", {"n_clusters": 3}, silhouette_mean=0.6, ari_mean=0.9),
        ])
        best = select_best(summary)
        self.assertEqual(json.loads(best["config_id"].iloc[0]), {"n_clusters": 2})
        best_dbi = select_best(summary.assign(davies_bouldin_mean=[2.0, 1.0]), criterion="davies_bouldin")
        self.assertEqual(json.loads(best_dbi["config_id"].iloc[0]), {"n_clusters": 3})

    def test_select_best_constraints(self) -> None:
        summary = pd.DataFrame([
            _summary_row("dbscan", {"eps": 1}, silhouette_mean=0.9, noise_fraction_mean=0.6),
            _summary_row("dbscan", {"eps": 2}, silhouette_mean=0.8, n_clusters_mean=1.0),
            _summary_row("dbscan", {"eps": 3}, silhouette_mean=0.85, n_clusters_mean=40.0),
            _summary_row("dbscan", {"eps": 4}, silhouette_mean=0.3),
            _summary_row("birch", {"t": 1}, silhouette_mean=0.4),
        ])
        best = select_best(summary, max_noise_fraction=0.3, max_clusters=15)
        chosen = dict(zip(best["algorithm"], best["config_id"].map(json.loads)))
        self.assertEqual(chosen, {"dbscan": {"eps": 4}, "birch": {"t": 1}})
        with self.assertRaises(ValueError):
            select_best(summary, criterion="ari")

    def test_run_clustering_experiments_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as out:
            best = run_clustering_experiments(
                ["toy"], seeds=[0, 1], output_dir=out, data_root=self.root, quick=True, log=None
            )
            folder = Path(out) / "toy" / "clustering"
            for name in ("all_experiments_results.csv", "aggregated_results.csv",
                         "best_configurations.csv", "best_configurations.json",
                         "scalability_results.csv", "analysis/parameter_influence.csv",
                         "analysis/dbscan_search_algorithm_effect.csv"):
                self.assertTrue((folder / name).is_file(), name)
            for name in ("all_experiments_results.csv", "aggregated_results.csv",
                         "best_configurations.csv", "scalability_results.csv"):
                self.assertTrue((Path(out) / name).is_file(), name)
            self.assertIn("scalability_time_vs_n.png", {p.name for p in (folder / "plots").glob("*.png")})
            self.assertEqual(set(best["toy"]["algorithm"]),
                             {"dbscan", "birch", "kmeans", "kmeans++", "kprototypes", "fcm"})
            plots = {p.name for p in (folder / "plots").glob("*.png")}
            self.assertIn("k_selection_silhouette.png", plots)
            self.assertIn("confusion_kprototypes.png", plots)
            self.assertIn("dbscan_k_distance.png", plots)
            runs = pd.read_csv(folder / "all_experiments_results.csv")
            self.assertTrue(np.all(runs.loc[runs["algorithm"] == "kmeans", "seed"].notna()))

    def test_next_experiment_dir_increments(self) -> None:
        with tempfile.TemporaryDirectory() as base:
            (Path(base) / "experiment_results_2").mkdir()
            (Path(base) / "other").mkdir()
            first = get_next_experiment_dir(base)
            self.assertEqual(first.name, "experiment_results_3")
            self.assertEqual(get_next_experiment_dir(base).name, "experiment_results_4")

    def test_analysis_tables(self) -> None:
        rows = run_algorithm(self.dataset, "dbscan", [
            {"eps": 0.2, "min_samples": 3, "metric": "euclidean", "algorithm": a}
            for a in ("auto", "kd_tree", "brute")
        ])
        rows += run_algorithm(self.dataset, "fcm", [
            {"n_clusters": 3, "m": 2.0, "init": "random_memberships", "stop_criterion": s, "tol": tol}
            for s in ("centers", "objective") for tol in (1e-3, 1e-6)
        ], seeds=[0, 1])
        runs = pd.DataFrame(rows)
        tables = analysis_tables(runs, summarize(runs))
        effect = tables["dbscan_search_algorithm_effect"]
        self.assertEqual(set(effect["param_algorithm"]), {"auto", "kd_tree", "brute"})
        self.assertTrue((effect["identical_partitions_across_algorithms"] == 1.0).all())
        stopping = tables["fcm_stopping_study"]
        self.assertEqual(len(stopping), 4)
        loose = stopping[(stopping["param_stop_criterion"] == "objective") & (stopping["param_tol"] == 1e-3)]
        tight = stopping[(stopping["param_stop_criterion"] == "objective") & (stopping["param_tol"] == 1e-6)]
        self.assertLessEqual(loose["n_iter_mean"].iloc[0], tight["n_iter_mean"].iloc[0])
        influence = tables["parameter_influence"]
        self.assertIn("tol", set(influence["parameter"]))

    def test_run_scalability(self) -> None:
        best = pd.DataFrame([
            {"algorithm": "kmeans", "config_id": config_id({"n_clusters": 3})},
            {"algorithm": "birch", "config_id": config_id({"threshold": 0.1, "n_clusters": 3})},
        ])
        table = run_scalability(self.dataset, best, fractions=(0.5, 1.0), seeds=(0, 1))
        self.assertEqual(sorted(table["n_samples"].unique()), [30, 60])
        self.assertEqual(table.loc[table["algorithm"] == "kmeans", "n_runs"].tolist(), [2, 2])
        self.assertEqual(table.loc[table["algorithm"] == "birch", "n_runs"].tolist(), [1, 1])

    def test_unknown_algorithm_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_clustering_experiments(["toy"], algorithms=["spectral"], data_root=self.root, log=None)


if __name__ == "__main__":
    unittest.main()
