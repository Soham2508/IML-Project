from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from iml_project_v3.experiments.pca_comparison import (
    compare_pca_variants,
    run_pca_comparison,
)
from tests.v3.fixtures import ToyDatasetTestCase


class PCAComparisonTests(ToyDatasetTestCase):
    def test_compare_pca_variants_matches_sklearn(self) -> None:
        table, embeddings = compare_pca_variants(self.dataset, variance=2, kernels=("linear", "rbf"))
        methods = list(table["method"])
        self.assertEqual(len(methods), 5)
        self.assertEqual(methods[0], "Own PCA (covariance)")
        self.assertEqual(methods[1], "sklearn PCA")
        self.assertTrue(methods[2].startswith("IncrementalPCA"))
        self.assertIn("KernelPCA (linear)", methods)
        self.assertIn("KernelPCA (rbf)", methods)

        # Own PCA and sklearn PCA must agree to floating-point precision.
        sk_row = table[table["method"] == "sklearn PCA"].iloc[0]
        self.assertLess(sk_row["max_abs_projection_diff_vs_own"], 1e-10)
        self.assertLess(sk_row["max_abs_eigenvalue_diff_vs_own"], 1e-10)

        # Linear KernelPCA projection must also match Own PCA closely.
        lin_row = table[table["method"] == "KernelPCA (linear)"].iloc[0]
        self.assertLess(lin_row["max_abs_projection_diff_vs_own"], 1e-8)

        for name in methods:
            self.assertEqual(embeddings[name].shape, (self.dataset.n_samples, 2))
            self.assertTrue(np.all(np.isfinite(embeddings[name])))

    def test_run_pca_comparison_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            combined = run_pca_comparison(
                datasets=("toy",),
                output_dir=out,
                data_root=self.root,
                variance=0.9,
                kernels=("linear", "rbf"),
                plots=True,
                log=None,
            )
            self.assertEqual(len(combined), 5)
            self.assertTrue((out / "pca_variants_comparison.csv").is_file())
            self.assertTrue((out / "toy" / "pca_comparison" / "pca_variants_comparison.csv").is_file())
            self.assertTrue((out / "toy" / "pca_comparison" / "summary.json").is_file())
            self.assertTrue((out / "toy" / "pca_comparison" / "pca_variants_2d.png").is_file())


if __name__ == "__main__":
    unittest.main()
