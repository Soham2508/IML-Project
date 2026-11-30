from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from iml_project_v3.utils.visualization import ClusteringVisualizer


class ConfusionAndCurvePlotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.viz = ClusteringVisualizer()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_confusion_matrix_saved(self) -> None:
        path = self.viz.plot_confusion_matrix(
            np.array([[5, 0, 1], [0, 4, 2]]), ["a", "b"], [-1, 0, 1], self.dir / "sub" / "cm.png"
        )
        self.assertTrue(path.is_file())
        self.assertGreater(path.stat().st_size, 0)

    def test_confusion_matrix_rejects_bad_shapes(self) -> None:
        with self.assertRaises(ValueError):
            self.viz.plot_confusion_matrix(np.ones((2, 2)), ["a"], [0, 1], self.dir / "x.png")
        with self.assertRaises(ValueError):
            self.viz.plot_confusion_matrix(-np.ones((1, 1)), ["a"], [0], self.dir / "x.png")

    def test_curves_with_std_band(self) -> None:
        path = self.viz.plot_curves(
            [2, 3, 4], {"A": [3.0, 2.0, 1.5], "B": [2.5, 2.0, 1.0]}, "K", "SSE",
            self.dir / "elbow.png", "Elbow", std={"A": [0.1, 0.1, 0.2]},
        )
        self.assertTrue(path.is_file())

    def test_curves_reject_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            self.viz.plot_curves([], {"A": []}, "x", "y", self.dir / "a.png", "t")
        with self.assertRaises(ValueError):
            self.viz.plot_curves([1, 2], {}, "x", "y", self.dir / "a.png", "t")
        with self.assertRaises(ValueError):
            self.viz.plot_curves([1, 2], {"A": [1.0]}, "x", "y", self.dir / "a.png", "t")


if __name__ == "__main__":
    unittest.main()
