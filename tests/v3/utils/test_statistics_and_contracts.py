from __future__ import annotations

import math
import unittest

import numpy as np

from iml_project_v3.utils.contracts import NOISE_LABEL, is_noise_label
from iml_project_v3.utils.statistics import nan_mean_std, summarize_per_seed


class StatisticsTests(unittest.TestCase):
    def test_nan_mean_std_ignores_nan(self) -> None:
        mean, std, count = nan_mean_std([1.0, float("nan"), 3.0])
        self.assertEqual((mean, count), (2.0, 2))
        self.assertAlmostEqual(std, float(np.std([1.0, 3.0])))

    def test_nan_mean_std_all_nan(self) -> None:
        mean, std, count = nan_mean_std([float("nan")])
        self.assertTrue(math.isnan(mean) and math.isnan(std))
        self.assertEqual(count, 0)

    def test_summarize_per_seed(self) -> None:
        summary = summarize_per_seed("sse", [[1.0, 3.0], [5.0, 5.0]])
        self.assertEqual(summary["sse_mean"], [2.0, 5.0])
        self.assertEqual(summary["sse_std"], [1.0, 0.0])
        self.assertEqual(summary["sse_per_seed"], [[1.0, 3.0], [5.0, 5.0]])


class ContractTests(unittest.TestCase):
    def test_is_noise_label(self) -> None:
        self.assertEqual(NOISE_LABEL, -1)
        self.assertTrue(is_noise_label(-1))
        self.assertTrue(is_noise_label(np.int64(-1)))
        for value in (-1.0, True, "-1", 0):
            with self.subTest(value=value):
                self.assertFalse(is_noise_label(value))


if __name__ == "__main__":
    unittest.main()
