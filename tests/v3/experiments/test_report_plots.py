from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from iml_project_v3.experiments import report_plots
from iml_project_v3.experiments.evaluation import ClusteringEvaluator
from iml_project_v3.experiments.execution import config_id
from iml_project_v3.utils.visualization import ClusteringVisualizer
from tests.v3.fixtures import ToyDatasetTestCase


class GroupedCurveTests(unittest.TestCase):
    def test_std_column_only_needed_with_std(self) -> None:
        frame = pd.DataFrame({"group": [1, 1, 2, 2], "x": [1, 2, 1, 2], "y_mean": [1.0, 2.0, 3.0, 4.0]})
        x_values, curves, stds = report_plots._grouped_curves(frame, "group", "x", "y_mean", str)
        self.assertEqual(x_values, [1, 2])
        self.assertEqual(curves, {"1": [1.0, 2.0], "2": [3.0, 4.0]})
        self.assertIsNone(stds)
        with self.assertRaises(KeyError):
            report_plots._grouped_curves(frame, "group", "x", "y_mean", str, with_std=True)


class ConfusionMatrixSeedTests(ToyDatasetTestCase):
    def test_seeded_algorithms_use_the_given_seed(self) -> None:
        best = pd.DataFrame([
            {"algorithm": "kmeans", "config_id": config_id({"n_clusters": 3})},
            {"algorithm": "birch", "config_id": config_id({"threshold": 0.1, "n_clusters": 3})},
        ])
        titles: list[str] = []

        class RecordingVisualizer(ClusteringVisualizer):
            def plot_confusion_matrix(self, *args, title: str = "", **kwargs) -> Path:
                titles.append(title)
                return super().plot_confusion_matrix(*args, title=title, **kwargs)

        with tempfile.TemporaryDirectory() as out:
            paths = report_plots._plot_confusion_matrices(
                RecordingVisualizer(dpi=50), self.dataset, best, ClusteringEvaluator(), Path(out), seed=7
            )
            self.assertEqual([p.name for p in paths], ["confusion_kmeans.png", "confusion_birch.png"])
        self.assertIn("seed 7", titles[0])
        self.assertIn("deterministic", titles[1])


if __name__ == "__main__":
    unittest.main()
