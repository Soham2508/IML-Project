from __future__ import annotations

import json
import unittest

import pandas as pd

from iml_project_v3.experiments.aggregation import select_best, summarize
from iml_project_v3.experiments.execution import config_id, run_algorithm
from tests.v3.fixtures import ToyDatasetTestCase


def _summary_row(algorithm: str, config: dict, **metrics: float) -> dict:
    row = {"dataset": "d", "algorithm": algorithm, "config_id": config_id(config),
           "n_clusters_mean": 3.0, "noise_fraction_mean": 0.0, "execution_time_mean": 1.0,
           "silhouette_mean": 0.5, "davies_bouldin_mean": 1.0, "calinski_harabasz_mean": 10.0,
           "ari_mean": 0.0}
    row.update(metrics)
    return row


class AggregationTests(ToyDatasetTestCase):
    def test_exact_ties_are_broken_by_config_id_not_time(self) -> None:
        summary = pd.DataFrame([
            _summary_row("dbscan", {"algorithm": "kd_tree"}, execution_time_mean=0.1),
            _summary_row("dbscan", {"algorithm": "auto"}, execution_time_mean=9.0),
        ])
        for order in (summary, summary.iloc[::-1]):
            best = select_best(order)
            self.assertEqual(json.loads(best["config_id"].iloc[0]), {"algorithm": "auto"})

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


if __name__ == "__main__":
    unittest.main()
