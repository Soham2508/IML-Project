from __future__ import annotations

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

from tests.v3.fixtures import write_toy_dataset

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("main_v3", ROOT / "main_v3.py")
main_v3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(main_v3)


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = write_toy_dataset(Path(self._tmp.name) / "data")
        self.out = Path(self._tmp.name) / "out"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, *args: str) -> str:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            main_v3.main([*args, "--data-root", str(self.root), "--output-dir", str(self.out)])
        return buffer.getvalue()

    def test_parse_param(self) -> None:
        self.assertEqual(main_v3._parse_param("n_clusters=3"), ("n_clusters", 3))
        self.assertEqual(main_v3._parse_param("gamma=0.5"), ("gamma", 0.5))
        self.assertEqual(main_v3._parse_param("gamma=None"), ("gamma", None))
        self.assertEqual(main_v3._parse_param("metric=cosine"), ("metric", "cosine"))
        self.assertEqual(main_v3._parse_param("categorical_features=[2]"), ("categorical_features", [2]))

    def test_all_parser_has_pca_defaults(self) -> None:
        args = main_v3.build_parser().parse_args(["all"])
        self.assertIsNone(args.algorithm)
        self.assertEqual(args.param, [])

    def test_single(self) -> None:
        text = self._run("single", "--dataset", "toy", "--algorithm", "kprototypes",
                         "--param", "n_clusters=3", "--param", "random_state=0")
        self.assertIn("categorical_features", text)
        self.assertIn("ari", text)
        self.assertTrue(any((self.out / "toy" / "single").glob("*.png")))

    def test_all_quick(self) -> None:
        self._run("all", "--datasets", "toy", "--quick", "--seeds", "2", "--no-plots",
                  "--algorithms", "kmeans", "kmeans++", "kprototypes", "--isomap-neighbors", "5")
        self.assertTrue((self.out / "toy" / "clustering" / "best_configurations.csv").is_file())
        self.assertTrue((self.out / "toy" / "dimensionality" / "summary.json").is_file())
        self.assertTrue((self.out / "pca_variants_comparison.csv").is_file())
        self.assertTrue((self.out / "toy" / "pca_comparison" / "pca_variants_comparison.csv").is_file())

    def test_pca_compare(self) -> None:
        text = self._run("pca-compare", "--datasets", "toy", "--kernels", "linear", "rbf")
        self.assertIn("Own PCA (covariance)", text)
        self.assertTrue((self.out / "pca_variants_comparison.csv").is_file())
        self.assertTrue((self.out / "toy" / "pca_comparison" / "pca_variants_2d.png").is_file())

    def test_pca_with_explicit_algorithm(self) -> None:
        text = self._run("pca", "--datasets", "toy", "--seeds", "2", "--algorithm", "kmeans",
                         "--param", "n_clusters=3", "--variance", "2", "--isomap-neighbors", "5")
        self.assertIn("Chosen k = 2", text)

    def test_diagnostics_parser(self) -> None:
        args = main_v3.build_parser().parse_args(
            ["diagnostics", "--sweep-dir", "results/x", "--stages", "fcm_m", "scaling"])
        self.assertEqual(args.stages, ["fcm_m", "scaling"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main_v3.build_parser().parse_args(["diagnostics", "--sweep-dir", "x", "--stages", "nope"])

    def test_diagnostics_requires_finished_sweep(self) -> None:
        with self.assertRaises(SystemExit):
            main_v3.main(["diagnostics", "--sweep-dir", str(self.out), "--data-root", str(self.root)])


if __name__ == "__main__":
    unittest.main()
