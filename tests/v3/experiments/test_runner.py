from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from iml_project_v3.experiments.runner import (
    load_best_configurations,
    run_clustering_experiments,
)
from tests.v3.fixtures import ToyDatasetTestCase


class RunnerTests(ToyDatasetTestCase):
    def test_plots_when_only_some_algorithms_run(self) -> None:
        for algorithms in (["kmeans"], ["dbscan", "birch"], ["fcm"]):
            with self.subTest(algorithms=algorithms), tempfile.TemporaryDirectory() as out:
                run_clustering_experiments(
                    ["toy"], algorithms=algorithms, seeds=[0], output_dir=out,
                    data_root=self.root, quick=True, scalability=False, log=None,
                )
                plots = list((Path(out) / "toy" / "clustering" / "plots").glob("*.png"))
                self.assertTrue(plots)

    def test_load_best_configurations(self) -> None:
        with tempfile.TemporaryDirectory() as out:
            self.assertIsNone(load_best_configurations(out, "toy", self.root))
            run_clustering_experiments(
                ["toy"], algorithms=["kmeans"], seeds=[0], output_dir=out, data_root=self.root,
                quick=True, plots=False, scalability=False, log=None,
            )
            best = load_best_configurations(out, "toy", self.root)
            self.assertEqual(list(best["algorithm"]), ["kmeans"])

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

    def test_unknown_algorithm_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_clustering_experiments(["toy"], algorithms=["spectral"], data_root=self.root, log=None)


if __name__ == "__main__":
    unittest.main()
