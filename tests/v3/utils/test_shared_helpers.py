from __future__ import annotations

import time
import unittest
import warnings

import numpy as np

from iml_project_v3.utils.datasets import (
    DATASET_ALIASES,
    DATASET_SPECS,
    canonical_dataset_name,
)
from iml_project_v3.utils.distances import squared_euclidean_matrix
from iml_project_v3.utils.labels import (
    as_label_vector,
    is_noise_label,
    noise_mask,
    summarize_labels,
    unique_labels_ordered,
)
from iml_project_v3.utils.statistics import run_k_seed_sweep
from iml_project_v3.utils.timing import timed_with_warnings
from iml_project_v3.utils.validation import (
    as_1d_float_array,
    check_float,
    check_int,
    check_n_clusters_for_samples,
    check_non_empty_str,
)


class LabelTests(unittest.TestCase):
    def test_noise_mask_by_dtype(self) -> None:
        np.testing.assert_array_equal(noise_mask(np.array([-1, 0, 2])), [True, False, False])
        np.testing.assert_array_equal(noise_mask(np.array([-1.0, 1.0])), [True, False])
        np.testing.assert_array_equal(
            noise_mask(np.array([-1, "a", True], dtype=object)), [True, False, False]
        )
        np.testing.assert_array_equal(noise_mask(np.array(["-1", "a"])), [False, False])
        self.assertFalse(is_noise_label(-1.0))

    def test_as_label_vector(self) -> None:
        decoded = as_label_vector(np.array([b"a", b"b"]))
        self.assertEqual(decoded.tolist(), ["a", "b"])
        for bad, error in [
            (None, TypeError),
            (np.zeros((2, 2)), ValueError),
            (np.array([]), ValueError),
            (np.array([0.0, np.nan]), ValueError),
            (np.array([1, None], dtype=object), ValueError),
            (np.array([1, float("inf")], dtype=object), ValueError),
        ]:
            with self.subTest(bad=bad), self.assertRaises(error):
                as_label_vector(bad)
        with self.assertRaises(ValueError):
            as_label_vector([0, 1, 2], n_samples=2)

    def test_unique_labels_and_summary(self) -> None:
        self.assertEqual(unique_labels_ordered(np.array([2, 0, 2])), [0, 2])
        self.assertEqual(unique_labels_ordered(np.array(["b", 1, "b"], dtype=object)), ["b", 1])
        summary = summarize_labels(np.array([-1, 1, 1, 0]))
        self.assertEqual((summary.n_clusters, summary.n_noise), (2, 1))
        self.assertEqual(summary.cluster_sizes, {0: 1, 1: 2})


class DatasetSpecTests(unittest.TestCase):
    def test_aliases_are_derived_from_the_specs(self) -> None:
        self.assertEqual(DATASET_ALIASES["tao-grid"], "grid")
        self.assertEqual(DATASET_ALIASES["heart"], "heart-statlog")
        for name in DATASET_SPECS:
            self.assertEqual(DATASET_ALIASES[name], name)
        self.assertEqual(canonical_dataset_name("TAO_Grid"), "grid")
        self.assertEqual(canonical_dataset_name("unknown"), "unknown")


class DistanceTests(unittest.TestCase):
    def test_matches_brute_force_and_exact_zero(self) -> None:
        rng = np.random.default_rng(0)
        X, centers = rng.normal(size=(20, 3)), rng.normal(size=(4, 3))
        expected = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        np.testing.assert_allclose(squared_euclidean_matrix(X, centers), expected)
        self.assertEqual(squared_euclidean_matrix(X, X[[3]])[3, 0], 0.0)


class TimingTests(unittest.TestCase):
    def test_records_elapsed_time_and_warnings(self) -> None:
        with timed_with_warnings() as timed:
            warnings.warn("first")
            warnings.warn("first")  # repeated warnings are recorded too
            time.sleep(0.001)
        self.assertGreater(timed.elapsed, 0.0)
        self.assertEqual(timed.warnings, ["first", "first"])


class ValidationExtensionTests(unittest.TestCase):
    def test_check_float_bounds_and_special_values(self) -> None:
        self.assertEqual(check_float("x", 1.0, at_most=1.0), 1.0)
        with self.assertRaises(ValueError):
            check_float("x", 1.5, at_most=1.0)
        with self.assertRaises(ValueError):
            check_float("x", 1.0, less_than=1.0)
        self.assertTrue(np.isnan(check_float("x", float("nan"), allow_nan=True)))
        self.assertEqual(check_float("p", float("inf"), greater_than=0, allow_infinite=True), float("inf"))
        with self.assertRaises(TypeError):
            check_float("x", np.bool_(True))
        with self.assertRaises(TypeError):
            check_int("k", np.bool_(True))

    def test_check_non_empty_str(self) -> None:
        self.assertEqual(check_non_empty_str("name", "a"), "a")
        with self.assertRaises(ValueError):
            check_non_empty_str("name", "  ")
        with self.assertRaises(TypeError):
            check_non_empty_str("name", 3)

    def test_as_1d_float_array(self) -> None:
        np.testing.assert_array_equal(as_1d_float_array([1, 2], "v"), [1.0, 2.0])
        self.assertTrue(np.isnan(as_1d_float_array([1, np.nan], "v", allow_nan=True)[1]))
        for values, kwargs in [
            ([], {}),
            ([[1.0]], {}),
            ([1.0, np.inf], {"allow_nan": True}),
            ([1.0, np.nan], {}),
            ([np.nan], {"allow_nan": True, "require_any_finite": True}),
            ([1 + 2j], {}),
            (["a"], {}),
        ]:
            with self.subTest(values=values, kwargs=kwargs), self.assertRaises(ValueError):
                as_1d_float_array(values, "v", **kwargs)

    def test_check_n_clusters_for_samples(self) -> None:
        check_n_clusters_for_samples(3, 3)
        with self.assertRaises(ValueError):
            check_n_clusters_for_samples(4, 3)


class KSeedSweepTests(unittest.TestCase):
    def test_summarizes_every_metric_per_k(self) -> None:
        calls = []

        def run(k: int, seed: int) -> dict[str, float]:
            calls.append((k, seed))
            return {"a": k + seed, "b": float("nan") if seed else 1.0}

        sweep = run_k_seed_sweep([2, 3], [0, 1], run, ("a", "b"), k_name="c_values")
        self.assertEqual(calls, [(2, 0), (2, 1), (3, 0), (3, 1)])
        self.assertEqual(sweep["c_values"], [2, 3])
        self.assertEqual(sweep["seeds"], [0, 1])
        self.assertEqual(sweep["a_mean"], [2.5, 3.5])
        self.assertEqual(sweep["a_std"], [0.5, 0.5])
        self.assertEqual(sweep["b_mean"], [1.0, 1.0])
        self.assertEqual(sweep["a_per_seed"], [[2.0, 3.0], [3.0, 4.0]])
        with self.assertRaises(ValueError):
            run_k_seed_sweep([], [0], run, ("a",))


if __name__ == "__main__":
    unittest.main()
