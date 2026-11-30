from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from iml_project_v3.core.pca import PCA
from iml_project_v3.experiments.dimensionality import (
    choose_best_algorithm,
    compare_spaces,
    run_dimensionality_analysis,
)
from iml_project_v3.utils.preprocessing import prepare_dataset
from tests.v3.fixtures import write_toy_dataset


class DimensionalityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = write_toy_dataset(Path(cls._tmp.name))
        cls.dataset = prepare_dataset("toy", str(cls.root))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_choose_best_from_clustering_results(self) -> None:
        best = pd.DataFrame([
            {"algorithm": "dbscan", "config_id": json.dumps({"eps": 1}), "silhouette_mean": 0.99},
            {"algorithm": "kmeans", "config_id": json.dumps({"n_clusters": 3}), "silhouette_mean": 0.7},
            {"algorithm": "kprototypes", "config_id": json.dumps({"n_clusters": 2}), "silhouette_mean": 0.8},
        ])
        algorithm, params, silhouette = choose_best_algorithm(self.dataset, best)
        self.assertEqual((algorithm, params, silhouette), ("kprototypes", {"n_clusters": 2}, 0.8))
        with self.assertRaises(ValueError):
            choose_best_algorithm(self.dataset, best[best["algorithm"] == "dbscan"])

    def test_choose_best_by_sweep_finds_three_groups(self) -> None:
        algorithm, params, _ = choose_best_algorithm(self.dataset, None, seeds=(0,), k_values=(2, 3, 4))
        self.assertIn(algorithm, ("kmeans", "kmeans++", "kprototypes"))
        self.assertEqual(params["n_clusters"], 3)

    def test_compare_spaces(self) -> None:
        Z = PCA(2).fit_transform(self.dataset.X)
        table, labelings = compare_spaces(self.dataset, "kmeans", {"n_clusters": 3}, Z, seeds=[0, 1])
        self.assertEqual(list(table["space"]), ["original", "pca (k=2)"])
        self.assertEqual(list(table["n_features"]), [self.dataset.X.shape[1], 2])
        for column in ("silhouette_mean", "ari_mean", "execution_time_mean", "stability_ari_between_seeds"):
            self.assertIn(column, table)
        self.assertAlmostEqual(table["agreement_ari_original_vs_pca"].iloc[0], 1.0)
        self.assertEqual([len(v) for v in labelings.values()], [2, 2])

    def test_kprototypes_runs_without_categoricals_in_reduced_space(self) -> None:
        Z = PCA(2).fit_transform(self.dataset.X)
        params = {"n_clusters": 3, "categorical_features": self.dataset.categorical_indices}
        table, _ = compare_spaces(self.dataset, "kprototypes", params, Z, seeds=[0])
        self.assertEqual(len(table), 2)

    def test_full_analysis_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as out:
            summary = run_dimensionality_analysis(
                "toy", output_dir=out, data_root=self.root, variance=0.9,
                algorithm="kmeans++", params={"n_clusters": 3}, seeds=[0, 1],
                isomap_neighbors=5, log=None,
            )
            folder = Path(out) / "toy" / "dimensionality"
            for name in ("pca_report.txt", "summary.json", "clustering_original_vs_pca.csv",
                         "isomap_neighbors_sweep.csv", "step2_original_data.png",
                         "step8_pca_subspace.png", "pca_scree.png", "pca_reconstruction_error.png",
                         "pca_vs_isomap_classes.png", "pca_vs_isomap_clusters_original.png",
                         "pca_vs_isomap_clusters_pca.png"):
                self.assertTrue((folder / name).is_file(), name)
            report = (folder / "pca_report.txt").read_text()
            self.assertIn("Step 4 - covariance matrix", report)
            self.assertIn("Step 7 - transformed data", report)
            pca = summary["pca"]
            self.assertGreaterEqual(pca["retained_variance"], 0.9)
            self.assertEqual(len(pca["reconstruction_mse_per_k"]), pca["n_features"])
            self.assertAlmostEqual(pca["reconstruction_mse_per_k"][-1], 0.0, places=12)
            self.assertEqual(summary["clustering"]["algorithm"], "kmeans++")

    def test_rejects_ineligible_algorithm(self) -> None:
        with self.assertRaises(ValueError):
            run_dimensionality_analysis("toy", data_root=self.root, algorithm="dbscan", log=None,
                                        output_dir=self._tmp.name)


if __name__ == "__main__":
    unittest.main()
