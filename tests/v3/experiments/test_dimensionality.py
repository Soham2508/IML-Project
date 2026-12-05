from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from iml_project_v3.core.pca import PCA
from iml_project_v3.experiments.dimensionality import (
    _resolve_clustering,
    _select_original_plot_columns,
    choose_best_algorithm,
    compare_spaces,
    format_pca_report,
    run_dimensionality_analysis,
)
from iml_project_v3.utils.preprocessing import PreparedDataset
from tests.v3.fixtures import ToyDatasetTestCase


class DimensionalityTests(ToyDatasetTestCase):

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

    def test_pca_report_lists_every_step(self) -> None:
        pca = PCA(2).fit(self.dataset.X)
        text = format_pca_report(pca, self.dataset.feature_names)
        for heading in ("Step 3", "Step 4", "Step 5", "Step 6", "Chosen k = 2", "Projection matrix"):
            self.assertIn(heading, text)
        with self.assertRaises(ValueError):
            format_pca_report(pca, ["only-one"])
        with self.assertRaises(RuntimeError):
            format_pca_report(PCA(2))

    def test_reconstruction_error_on_numeric_attributes(self) -> None:
        with tempfile.TemporaryDirectory() as out:
            summary = run_dimensionality_analysis(
                "toy", output_dir=out, data_root=self.root, variance=1, algorithm="kmeans",
                params={"n_clusters": 3}, seeds=[0], isomap_neighbors=5, log=None,
            )["pca"]
        numeric = [j for j, name in enumerate(self.dataset.feature_names) if name in ("a", "b")]
        self.assertEqual(summary["n_numeric_columns"], len(numeric))
        pca = PCA(1).fit(self.dataset.X)
        X_hat = pca.inverse_transform(pca.transform(self.dataset.X))
        expected = float(np.mean((self.dataset.X[:, numeric] - X_hat[:, numeric]) ** 2))
        self.assertAlmostEqual(summary["reconstruction_mse_numeric"], expected)
        self.assertAlmostEqual(summary["reconstruction_mse"], pca.reconstruction_error(self.dataset.X))

    def test_rejects_empty_seeds(self) -> None:
        with self.assertRaises(ValueError):
            run_dimensionality_analysis("toy", data_root=self.root, algorithm="kmeans", seeds=[],
                                        log=None, output_dir=self.root)

    def test_single_feature_data_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            (root / "line").mkdir(parents=True)
            rows = "\n".join(f"{v / 10:.2f},{'x' if v < 15 else 'y'}" for v in range(30))
            (root / "line" / "line.arff").write_text(
                "@RELATION line\n@ATTRIBUTE a REAL\n@ATTRIBUTE class {x,y}\n@DATA\n" + rows + "\n"
            )
            summary = run_dimensionality_analysis(
                "line", output_dir=Path(tmp) / "out", data_root=root, algorithm="kmeans",
                params={"n_clusters": 2}, seeds=[0], isomap_neighbors=5, log=None,
            )
            folder = Path(tmp) / "out" / "line" / "dimensionality"
            self.assertTrue((folder / "summary.json").is_file())
            self.assertFalse((folder / "step2_original_data.png").exists())
        self.assertEqual(summary["pca"]["n_components"], 1)

    def test_rejects_ineligible_algorithm(self) -> None:
        with self.assertRaises(ValueError):
            run_dimensionality_analysis("toy", data_root=self.root, algorithm="dbscan", log=None,
                                        output_dir=self.root)

    def test_select_original_plot_columns_prefers_numeric_over_onehot(self) -> None:
        rng = np.random.default_rng(0)
        n = 60
        X = np.column_stack([
            rng.uniform(0.0, 0.2, size=n),   # low-variance numeric
            rng.uniform(0.0, 0.15, size=n),  # low-variance numeric
            np.tile([0.0, 1.0], n // 2),     # high-variance one-hot (var=0.25)
            np.tile([1.0, 0.0], n // 2),     # high-variance one-hot (var=0.25)
        ])
        ds = PreparedDataset(
            name="mixed",
            X=X,
            feature_names=["num_a", "num_b", "cat=x", "cat=y"],
            y=np.zeros(n, dtype=np.int64),
            class_names=["0"],
            X_mixed=X[:, :3],
            attribute_names=["num_a", "num_b", "cat"],
            categorical_indices=[2],
            encoding="ordinal",
            info={"attribute_roles": {"num_a": "numeric", "num_b": "numeric"}},
        )
        self.assertEqual(_select_original_plot_columns(ds), (0, 1))

    def test_resolve_clustering_never_uses_class_count(self) -> None:
        ds = PreparedDataset(
            name="toy7",
            X=self.dataset.X,
            feature_names=self.dataset.feature_names,
            y=np.arange(self.dataset.n_samples, dtype=np.int64) % 7,
            class_names=[f"c{i}" for i in range(7)],
            X_mixed=self.dataset.X_mixed,
            attribute_names=self.dataset.attribute_names,
            categorical_indices=self.dataset.categorical_indices,
            encoding=self.dataset.encoding,
            info=self.dataset.info,
        )
        alg, params = _resolve_clustering(ds, "kmeans", None, None, lambda _: None)
        self.assertEqual(alg, "kmeans")
        self.assertEqual(params["n_clusters"], 3)

    def test_choose_best_algorithm_respects_criterion_and_tiebreaks(self) -> None:
        best = pd.DataFrame([
            {
                "algorithm": "kmeans++",
                "config_id": json.dumps({"n_clusters": 4}),
                "silhouette_mean": 0.7,
                "davies_bouldin_mean": 0.4,
            },
            {
                "algorithm": "kmeans",
                "config_id": json.dumps({"n_clusters": 3}),
                "silhouette_mean": 0.7,
                "davies_bouldin_mean": 0.9,
            },
        ])
        alg_db, params_db, score_db = choose_best_algorithm(
            self.dataset, best, criterion="davies_bouldin"
        )
        self.assertEqual((alg_db, params_db, score_db), ("kmeans++", {"n_clusters": 4}, 0.4))

        alg_sil, params_sil, _ = choose_best_algorithm(
            self.dataset, best, criterion="silhouette"
        )
        self.assertEqual((alg_sil, params_sil), ("kmeans", {"n_clusters": 3}))


if __name__ == "__main__":
    unittest.main()
