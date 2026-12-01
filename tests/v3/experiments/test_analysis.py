from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from iml_project_v3.experiments.aggregation import summarize
from iml_project_v3.experiments.analysis import (
    analysis_tables,
    criterion_comparison,
    run_scalability,
)
from iml_project_v3.experiments.execution import config_id, run_algorithm
from tests.v3.fixtures import ToyDatasetTestCase


class AnalysisTests(ToyDatasetTestCase):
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

    def test_dbscan_timing_uses_population_std(self) -> None:
        rows = run_algorithm(self.dataset, "dbscan", [
            {"eps": eps, "min_samples": 3, "metric": "euclidean", "algorithm": "auto"} for eps in (0.2, 0.4)
        ])
        rows += run_algorithm(self.dataset, "dbscan", [
            {"eps": 0.2, "min_samples": 3, "metric": "cosine", "algorithm": "brute"}
        ])
        runs = pd.DataFrame(rows)
        effect = analysis_tables(runs, summarize(runs))["dbscan_search_algorithm_effect"]
        single = effect[effect["n_configs"] == 1]
        self.assertEqual(single["execution_time_std"].tolist(), [0.0])
        euclidean = runs[runs["param_metric"] == "euclidean"]["execution_time"]
        self.assertAlmostEqual(
            effect.loc[effect["param_metric"] == "euclidean", "execution_time_std"].iloc[0],
            float(np.std(euclidean)),
        )

    def test_tolerates_nan_silhouettes_and_missing_columns(self) -> None:
        rows = run_algorithm(self.dataset, "kmeans", [{"n_clusters": 1, "max_iter": 5}, {"n_clusters": 1, "max_iter": 10}],
                             seeds=[0])
        runs = pd.DataFrame(rows)
        summary = summarize(runs)
        self.assertTrue(summary["silhouette_mean"].isna().all())
        influence = analysis_tables(runs, summary)["parameter_influence"]
        self.assertIsNone(influence["best_value_by_silhouette"].iloc[0])
        tables = analysis_tables(runs.drop(columns="error"), summary)
        self.assertNotIn("fcm_stopping_study", tables)

    def test_criterion_comparison(self) -> None:
        rows = run_algorithm(self.dataset, "kmeans", [{"n_clusters": k} for k in (2, 3, 4)], seeds=[0])
        rows += run_algorithm(self.dataset, "birch", [{"threshold": 0.1, "n_clusters": k} for k in (2, 3)])
        summary = summarize(pd.DataFrame(rows))
        table = criterion_comparison(summary)
        self.assertEqual(set(table["criterion"]), {"silhouette", "davies_bouldin", "calinski_harabasz"})
        self.assertEqual(set(table["scope"]), {"kmeans", "birch", "overall"})
        self.assertEqual(len(table), 9)
        kmeans = table[table["scope"] == "kmeans"]
        # Three well-separated groups: every criterion picks K=3.
        self.assertEqual(set(kmeans["config_id"]), {'{"n_clusters": 3}'})
        self.assertTrue(kmeans["all_criteria_agree"].all())
        self.assertIn("criterion_comparison", analysis_tables(pd.DataFrame(rows), summary))
        self.assertTrue(criterion_comparison(summary, max_clusters=1).empty)

    def test_run_scalability(self) -> None:
        best = pd.DataFrame([
            {"algorithm": "kmeans", "config_id": config_id({"n_clusters": 3})},
            {"algorithm": "birch", "config_id": config_id({"threshold": 0.1, "n_clusters": 3})},
        ])
        table = run_scalability(self.dataset, best, fractions=(0.5, 1.0), seeds=(0, 1))
        self.assertEqual(sorted(table["n_samples"].unique()), [30, 60])
        self.assertEqual(table.loc[table["algorithm"] == "kmeans", "n_runs"].tolist(), [2, 2])
        self.assertEqual(table.loc[table["algorithm"] == "birch", "n_runs"].tolist(), [1, 1])


if __name__ == "__main__":
    unittest.main()
