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

    def test_dpi_is_configurable_and_used_by_every_plot(self) -> None:
        from PIL import Image

        for dpi in (72, 150):
            visualizer = ClusteringVisualizer(dpi=dpi)
            paths = [
                visualizer.plot_curves([1, 2], {"A": [1.0, 2.0]}, "x", "y", self.dir / f"c{dpi}.png", "t",
                                       ylim=(0.0, 3.0)),
                visualizer.plot_confusion_matrix(np.eye(2), ["a", "b"], [0, 1], self.dir / f"m{dpi}.png"),
                visualizer.plot_clusters(np.eye(2), np.array([b"a", b"b"]), "t", self.dir / f"s{dpi}.png"),
            ]
            for path in paths:
                with Image.open(path) as image:
                    self.assertAlmostEqual(image.info["dpi"][0], dpi, places=0)
        self.assertEqual(ClusteringVisualizer().dpi, 300)
        with self.assertRaises(ValueError):
            ClusteringVisualizer(dpi=0)

    def test_curves_allow_nan_gaps_and_check_std_shape(self) -> None:
        path = self.viz.plot_curves([1, 2, 3], {"A": [1.0, np.nan, 2.0]}, "x", "y", self.dir / "n.png", "t")
        self.assertTrue(path.is_file())
        with self.assertRaises(ValueError):
            self.viz.plot_curves([1, 2], {"A": [1.0, 2.0]}, "x", "y", self.dir / "s.png", "t",
                                 std={"A": [0.1]})

    def test_curves_reject_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            self.viz.plot_curves([], {"A": []}, "x", "y", self.dir / "a.png", "t")
        with self.assertRaises(ValueError):
            self.viz.plot_curves([1, 2], {}, "x", "y", self.dir / "a.png", "t")
        with self.assertRaises(ValueError):
            self.viz.plot_curves([1, 2], {"A": [1.0]}, "x", "y", self.dir / "a.png", "t")

    def test_curves_reject_bad_ylim(self) -> None:
        for ylim in [(0.0,), (0.0, 1.0, 2.0), (0.0, np.inf), (np.nan, 1.0)]:
            with self.subTest(ylim=ylim), self.assertRaises(ValueError):
                self.viz.plot_curves([1, 2], {"A": [1.0, 2.0]}, "x", "y", self.dir / "y.png", "t",
                                     ylim=ylim)


if __name__ == "__main__":
    unittest.main()
