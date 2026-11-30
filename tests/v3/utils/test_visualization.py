from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from iml_project_v3.utils.visualization import ClusteringVisualizer


class TestClusteringVisualizer(unittest.TestCase):
    """Automated tests for ``ClusteringVisualizer`` (Work Plan section 6)."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.output_dir = Path(self.temp_dir.name)
        self.visualizer = ClusteringVisualizer()
        self.X = np.array(
            [
                [1.0, 2.0],
                [1.5, 2.5],
                [5.0, 6.0],
                [5.5, 6.5],
                [9.0, 2.0],
            ],
            dtype=np.float64,
        )
        self.labels = np.array([0, 0, 1, 1, -1], dtype=np.int64)

    def assert_valid_png(self, path: Path) -> None:
        self.assertIsInstance(path, Path)
        self.assertTrue(path.exists())
        self.assertTrue(path.is_file())
        self.assertGreater(path.stat().st_size, 0)
        with path.open("rb") as handle:
            self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")

    # --- public interface contract (Plan section 6.1) ------------------------

    def test_public_signatures_match_work_plan(self) -> None:
        sig1 = inspect.signature(ClusteringVisualizer.plot_original_data)
        self.assertEqual(
            [
                (p.name, p.annotation, p.default)
                for p in list(sig1.parameters.values())[1:]
            ],
            [
                ("X", "npt.NDArray[np.float64]", inspect.Parameter.empty),
                ("feature_names", "list[str]", inspect.Parameter.empty),
                ("save_path", "str | Path", inspect.Parameter.empty),
                ("dimensions", "tuple[int, int]", (0, 1)),
                ("title", "str", "Original data"),
            ],
        )
        self.assertEqual(sig1.return_annotation, "Path")

        sig2 = inspect.signature(ClusteringVisualizer.plot_clusters)
        self.assertEqual(
            [
                (p.name, p.annotation, p.default)
                for p in list(sig2.parameters.values())[1:]
            ],
            [
                ("X_2d", "npt.NDArray[np.float64]", inspect.Parameter.empty),
                ("labels", "npt.NDArray[Any]", inspect.Parameter.empty),
                ("title", "str", inspect.Parameter.empty),
                ("save_path", "str | Path", inspect.Parameter.empty),
                ("x_label", "str", "Component 1"),
                ("y_label", "str", "Component 2"),
            ],
        )
        self.assertEqual(sig2.return_annotation, "Path")

        sig3 = inspect.signature(ClusteringVisualizer.plot_algorithm_comparison)
        self.assertEqual(
            [
                (p.name, p.annotation, p.default)
                for p in list(sig3.parameters.values())[1:]
            ],
            [
                ("results", "dict[str, list[float]]", inspect.Parameter.empty),
                ("metric", "str", inspect.Parameter.empty),
                ("save_path", "str | Path", inspect.Parameter.empty),
                ("title", "str | None", None),
            ],
        )
        self.assertEqual(sig3.return_annotation, "Path")

        sig4 = inspect.signature(ClusteringVisualizer.plot_parameter_sensitivity)
        self.assertEqual(
            [
                (p.name, p.annotation, p.default)
                for p in list(sig4.parameters.values())[1:]
            ],
            [
                ("parameter_values", "list[float]", inspect.Parameter.empty),
                ("metric_values", "list[float]", inspect.Parameter.empty),
                ("parameter_name", "str", inspect.Parameter.empty),
                ("metric_name", "str", inspect.Parameter.empty),
                ("save_path", "str | Path", inspect.Parameter.empty),
                ("title", "str | None", None),
            ],
        )
        self.assertEqual(sig4.return_annotation, "Path")

        sig5 = inspect.signature(ClusteringVisualizer.plot_dimensionality_comparison)
        self.assertEqual(
            [
                (p.name, p.annotation, p.default)
                for p in list(sig5.parameters.values())[1:]
            ],
            [
                (
                    "original_embedding",
                    "npt.NDArray[np.float64]",
                    inspect.Parameter.empty,
                ),
                (
                    "reduced_embedding",
                    "npt.NDArray[np.float64]",
                    inspect.Parameter.empty,
                ),
                ("labels", "npt.NDArray[Any]", inspect.Parameter.empty),
                ("save_path", "str | Path", inspect.Parameter.empty),
                ("original_title", "str", "Original representation"),
                ("reduced_title", "str", "Reduced representation"),
            ],
        )
        self.assertEqual(sig5.return_annotation, "Path")

    # --- 1. original data ----------------------------------------------------

    def test_plot_original_data_and_nested_dir_creation(self) -> None:
        output = self.output_dir / "nested" / "sub" / "original.png"
        result = self.visualizer.plot_original_data(
            X=self.X,
            feature_names=["Feature 1", "Feature 2"],
            save_path=str(output),
        )
        self.assert_valid_png(result)
        self.assertEqual(result, output)

    def test_original_data_rejects_fewer_than_two_features(self) -> None:
        with self.assertRaises(ValueError):
            self.visualizer.plot_original_data(
                X=np.array([[1.0], [2.0], [3.0]]),
                feature_names=["Only feature"],
                save_path=self.output_dir / "one_feature.png",
            )

    def test_original_data_invalid_dimensions_and_names(self) -> None:
        with self.assertRaises(ValueError):
            self.visualizer.plot_original_data(
                X=self.X,
                feature_names=["Feature 1", "Feature 2"],
                save_path=self.output_dir / "invalid.png",
                dimensions=(0, 0),
            )
        with self.assertRaises(ValueError):
            self.visualizer.plot_original_data(
                X=self.X,
                feature_names=["Feature 1"],
                save_path=self.output_dir / "invalid_names.png",
            )
        with self.assertRaises(TypeError):
            self.visualizer.plot_original_data(
                X=np.array([[1 + 2j, 3.0], [4.0, 5.0]]),
                feature_names=["f1", "f2"],
                save_path=self.output_dir / "complex.png",
            )

    # --- 2. clusters ---------------------------------------------------------

    def test_plot_clusters_with_noise_and_string_labels(self) -> None:
        out_int = self.visualizer.plot_clusters(
            X_2d=self.X,
            labels=self.labels,
            title="Clustering Test",
            save_path=self.output_dir / "clusters.png",
        )
        self.assert_valid_png(out_int)

        out_str = self.visualizer.plot_clusters(
            X_2d=self.X,
            labels=np.array(["black", "black", "white", "white", "black"]),
            title="Ground Truth Classes",
            save_path=self.output_dir / "clusters_str.png",
        )
        self.assert_valid_png(out_str)

    def test_plot_clusters_many_clusters_and_all_noise(self) -> None:
        rng = np.random.default_rng(0)
        X_many = rng.normal(size=(40, 2))
        labels_many = np.arange(40) % 16
        out_many = self.visualizer.plot_clusters(
            X_2d=X_many,
            labels=labels_many,
            title="16 Clusters",
            save_path=self.output_dir / "clusters_many.png",
        )
        self.assert_valid_png(out_many)

        out_noise = self.visualizer.plot_clusters(
            X_2d=self.X,
            labels=np.full(len(self.X), -1, dtype=np.int64),
            title="All Noise",
            save_path=self.output_dir / "clusters_noise.png",
        )
        self.assert_valid_png(out_noise)

    def test_clusters_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            self.visualizer.plot_clusters(
                X_2d=self.X,
                labels=np.array([0, 1]),
                title="Invalid Labels",
                save_path=self.output_dir / "invalid_clusters.png",
            )
        with self.assertRaises(ValueError):
            self.visualizer.plot_clusters(
                X_2d=np.zeros((5, 3)),
                labels=self.labels,
                title="Wrong Dim",
                save_path=self.output_dir / "invalid_dim.png",
            )

    # --- 3. algorithm comparison ---------------------------------------------

    def test_plot_algorithm_comparison_and_nan_handling(self) -> None:
        results = {
            "K-Means": [0.70, 0.75, 0.72],
            "DBSCAN": [0.80, float("nan"), 0.82],
            "BIRCH": [float("nan"), float("nan")],
        }
        output = self.visualizer.plot_algorithm_comparison(
            results=results,
            metric="Davies-Bouldin Index",
            save_path=self.output_dir / "algorithm_comparison.png",
        )
        self.assert_valid_png(output)

    def test_algorithm_comparison_rejects_infinite_and_empty(self) -> None:
        with self.assertRaises(ValueError):
            self.visualizer.plot_algorithm_comparison(
                results={"K-Means": [0.70, float("inf")]},
                metric="ARI",
                save_path=self.output_dir / "inf_comparison.png",
            )
        with self.assertRaises(ValueError):
            self.visualizer.plot_algorithm_comparison(
                results={},
                metric="ARI",
                save_path=self.output_dir / "empty_comparison.png",
            )

    # --- 4. parameter sensitivity --------------------------------------------

    def test_plot_parameter_sensitivity_allows_nan_gaps(self) -> None:
        output = self.visualizer.plot_parameter_sensitivity(
            parameter_values=[0.1, 0.2, 0.3, 0.4],
            metric_values=[float("nan"), 0.55, 0.70, 0.65],
            parameter_name="DBSCAN eps",
            metric_name="DBI",
            save_path=self.output_dir / "sensitivity.png",
        )
        self.assert_valid_png(output)

    def test_parameter_sensitivity_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            self.visualizer.plot_parameter_sensitivity(
                parameter_values=[0.1, 0.2, 0.3],
                metric_values=[0.40, 0.55],
                parameter_name="eps",
                metric_name="ARI",
                save_path=self.output_dir / "invalid_lengths.png",
            )
        with self.assertRaises(ValueError):
            self.visualizer.plot_parameter_sensitivity(
                parameter_values=[0.1, 0.2],
                metric_values=[float("nan"), float("nan")],
                parameter_name="eps",
                metric_name="DBI",
                save_path=self.output_dir / "all_nan.png",
            )
        with self.assertRaises(ValueError):
            self.visualizer.plot_parameter_sensitivity(
                parameter_values=[0.1, 0.2],
                metric_values=[0.5, float("inf")],
                parameter_name="eps",
                metric_name="DBI",
                save_path=self.output_dir / "inf_metric.png",
            )

    # --- 5. dimensionality comparison ----------------------------------------

    def test_plot_dimensionality_comparison_int_and_string_labels(self) -> None:
        reduced = np.array(
            [[0.5, 1.0], [0.8, 1.5], [3.0, 4.0], [3.5, 4.5], [6.0, 1.0]],
            dtype=np.float64,
        )
        out_int = self.visualizer.plot_dimensionality_comparison(
            original_embedding=self.X,
            reduced_embedding=reduced,
            labels=self.labels,
            save_path=self.output_dir / "dim_int.png",
        )
        self.assert_valid_png(out_int)

        out_str = self.visualizer.plot_dimensionality_comparison(
            original_embedding=self.X,
            reduced_embedding=reduced,
            labels=np.array(["absent", "absent", "present", "present", "absent"]),
            save_path=self.output_dir / "dim_str.png",
            original_title="PCA (original)",
            reduced_title="Isomap (reduced)",
        )
        self.assert_valid_png(out_str)

    def test_dimensionality_comparison_invalid_shapes(self) -> None:
        with self.assertRaises(ValueError):
            self.visualizer.plot_dimensionality_comparison(
                original_embedding=self.X,
                reduced_embedding=np.array([[1.0, 2.0], [3.0, 4.0]]),
                labels=self.labels,
                save_path=self.output_dir / "invalid_dim.png",
            )

    # --- hygiene: input immutability & zero leaked pyplot figures ------------

    def test_inputs_not_mutated_and_no_pyplot_figures_leaked(self) -> None:
        X_before = self.X.copy()
        labels_before = self.labels.copy()
        reduced = self.X * 0.5
        figures_before = set(plt.get_fignums())

        self.visualizer.plot_original_data(
            self.X, ["f1", "f2"], self.output_dir / "c1.png"
        )
        self.visualizer.plot_clusters(
            self.X, self.labels, "Clusters", self.output_dir / "c2.png"
        )
        self.visualizer.plot_algorithm_comparison(
            {"KM": [0.5, 0.6]}, "ARI", self.output_dir / "c3.png"
        )
        self.visualizer.plot_parameter_sensitivity(
            [1.0, 2.0], [0.5, 0.7], "K", "ARI", self.output_dir / "c4.png"
        )
        self.visualizer.plot_dimensionality_comparison(
            self.X, reduced, self.labels, self.output_dir / "c5.png"
        )

        self.assertEqual(figures_before, set(plt.get_fignums()))
        np.testing.assert_array_equal(self.X, X_before)
        np.testing.assert_array_equal(self.labels, labels_before)


if __name__ == "__main__":
    unittest.main()
