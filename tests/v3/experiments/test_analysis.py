from __future__ import annotations

import unittest

import pandas as pd

from iml_project_v3.experiments.aggregation import summarize
from iml_project_v3.experiments.analysis import analysis_tables, run_scalability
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
