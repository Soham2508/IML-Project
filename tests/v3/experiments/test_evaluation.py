"""Tests for iml_project_v3.experiments.evaluation (owner: Bhavan)."""

from __future__ import annotations

import inspect
import itertools
import math
import unittest

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score

from iml_project_v3.experiments.evaluation import (
    COUNT_KEYS,
    EXTERNAL_KEYS,
    INTERNAL_KEYS,
    ClusteringEvaluator,
)
from iml_project_v3.utils.contracts import EvaluationResult

ALL_KEYS = set(EXTERNAL_KEYS + INTERNAL_KEYS + COUNT_KEYS)


def brute_force_pairwise_f(
    true: np.ndarray, pred: np.ndarray, beta: float = 1.0
) -> float:
    tp = fp = fn = 0
    for i, j in itertools.combinations(range(len(true)), 2):
        same_t = true[i] == true[j]
        same_p = pred[i] == pred[j]
        tp += same_t and same_p
        fp += same_p and not same_t
        fn += same_t and not same_p
    p = tp / (tp + fp)
    r = tp / (tp + fn)
    return (1 + beta**2) * p * r / (beta**2 * p + r)


class ClusteringEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ev = ClusteringEvaluator()
        X, y = make_blobs(n_samples=150, centers=3, cluster_std=0.5, random_state=42)
        self.X = X.astype(np.float64)
        self.y = y

    # ----------------------------------------------------------------- #
    # Public contract signatures (Plan section 5.1)
    # ----------------------------------------------------------------- #
    def test_public_signatures_match_work_plan(self) -> None:
        sig_eval = inspect.signature(ClusteringEvaluator.evaluate)
        self.assertEqual(
            [
                (p.name, p.annotation, p.default)
                for p in list(sig_eval.parameters.values())[1:]
            ],
            [
                ("X", "npt.NDArray[np.float64]", inspect.Parameter.empty),
                ("labels_pred", "npt.NDArray[Any]", inspect.Parameter.empty),
                ("labels_true", "npt.NDArray[Any] | None", None),
            ],
        )
        self.assertEqual(sig_eval.return_annotation, "EvaluationResult")

        for method_name in ("adjusted_rand_index", "purity"):
            sig = inspect.signature(getattr(ClusteringEvaluator, method_name))
            self.assertEqual(
                [
                    (p.name, p.annotation, p.default)
                    for p in list(sig.parameters.values())[1:]
                ],
                [
                    ("labels_true", "npt.NDArray[Any]", inspect.Parameter.empty),
                    ("labels_pred", "npt.NDArray[Any]", inspect.Parameter.empty),
                ],
            )
            self.assertEqual(sig.return_annotation, "float")

        sig_dbi = inspect.signature(ClusteringEvaluator.davies_bouldin_index)
        self.assertEqual(
            [
                (p.name, p.annotation, p.default)
                for p in list(sig_dbi.parameters.values())[1:]
            ],
            [
                ("X", "npt.NDArray[np.float64]", inspect.Parameter.empty),
                ("labels_pred", "npt.NDArray[Any]", inspect.Parameter.empty),
            ],
        )
        self.assertEqual(sig_dbi.return_annotation, "float")

        sig_f = inspect.signature(ClusteringEvaluator.f_measure)
        self.assertEqual(
            [
                (p.name, p.annotation, p.default)
                for p in list(sig_f.parameters.values())[1:]
            ],
            [
                ("labels_true", "npt.NDArray[Any]", inspect.Parameter.empty),
                ("labels_pred", "npt.NDArray[Any]", inspect.Parameter.empty),
                ("beta", "float", 1.0),
            ],
        )
        self.assertEqual(sig_f.return_annotation, "float")

        sig_cm = inspect.signature(ClusteringEvaluator.confusion_matrix)
        self.assertEqual(
            [
                (p.name, p.annotation, p.default)
                for p in list(sig_cm.parameters.values())[1:]
            ],
            [
                ("labels_true", "npt.NDArray[Any]", inspect.Parameter.empty),
                ("labels_pred", "npt.NDArray[Any]", inspect.Parameter.empty),
            ],
        )
        self.assertEqual(
            sig_cm.return_annotation,
            "tuple[npt.NDArray[np.int64], list[Any], list[Any]]",
        )

        sig_agg = inspect.signature(ClusteringEvaluator.aggregate_results)
        self.assertEqual(
            [
                (p.name, p.annotation, p.default)
                for p in list(sig_agg.parameters.values())[1:]
            ],
            [("results", "list[EvaluationResult]", inspect.Parameter.empty)],
        )
        self.assertEqual(sig_agg.return_annotation, "EvaluationResult")

    # ----------------------------------------------------------------- #
    # Perfect and permuted clustering
    # ----------------------------------------------------------------- #
    def test_perfect_clustering(self) -> None:
        res = self.ev.evaluate(self.X, self.y, self.y)
        self.assertIsInstance(res, EvaluationResult)
        self.assertEqual(set(res.metrics), ALL_KEYS)
        for key in (
            "ari",
            "purity",
            "f_measure",
            "pairwise_precision",
            "pairwise_recall",
            "ari_no_noise",
            "purity_no_noise",
            "f_measure_no_noise",
        ):
            self.assertAlmostEqual(res.metrics[key], 1.0)
        self.assertEqual(res.metrics["n_clusters"], 3)
        self.assertEqual(res.metrics["n_noise"], 0)
        self.assertAlmostEqual(
            res.metrics["davies_bouldin"], davies_bouldin_score(self.X, self.y)
        )
        self.assertTrue(all(isinstance(v, float) for v in res.metrics.values()))

    def test_permuted_cluster_ids_give_identical_scores(self) -> None:
        permuted = np.array([{0: 7, 1: 2, 2: 0}[v] for v in self.y])
        a = self.ev.evaluate(self.X, self.y, self.y)
        b = self.ev.evaluate(self.X, permuted, self.y)
        for key in ALL_KEYS:
            if math.isnan(a.metrics[key]):
                self.assertTrue(math.isnan(b.metrics[key]))
            else:
                self.assertAlmostEqual(a.metrics[key], b.metrics[key])
        self.assertAlmostEqual(b.metrics["ari"], 1.0)

    def test_string_class_labels(self) -> None:
        true = np.array(["tested_negative"] * 3 + ["tested_positive"] * 3, dtype=object)
        pred = np.array([5, 5, 5, 9, 9, 9])
        self.assertEqual(self.ev.purity(true, pred), 1.0)
        self.assertAlmostEqual(self.ev.adjusted_rand_index(true, pred), 1.0)
        m, t_order, p_order = self.ev.confusion_matrix(true, pred)
        self.assertEqual(t_order, ["tested_negative", "tested_positive"])
        self.assertEqual(p_order, [5, 9])
        self.assertEqual(m.tolist(), [[3, 0], [0, 3]])

    def test_bytes_class_labels_from_arff(self) -> None:
        as_bytes = np.array([f"class{v}".encode() for v in self.y], dtype=object)
        res = self.ev.evaluate(self.X, self.y, as_bytes)
        self.assertAlmostEqual(res.metrics["ari"], 1.0)
        self.assertEqual(
            res.metadata["confusion_matrix"]["true_label_order"],
            ["class0", "class1", "class2"],
        )

    # ----------------------------------------------------------------- #
    # Individual metrics
    # ----------------------------------------------------------------- #
    def test_purity_matches_slide_example(self) -> None:
        # Session 3 slides: clusters with class counts (5,1,0), (1,4,1), (2,0,3)
        true = np.array([0] * 5 + [1] + [0] + [1] * 4 + [2] + [0] * 2 + [2] * 3)
        pred = np.array([0] * 6 + [1] * 6 + [2] * 5)
        self.assertAlmostEqual(self.ev.purity(true, pred), (5 + 4 + 3) / 17)

    def test_ari_matches_sklearn(self) -> None:
        rng = np.random.default_rng(0)
        true, pred = rng.integers(0, 4, 80), rng.integers(0, 5, 80)
        self.assertAlmostEqual(
            self.ev.adjusted_rand_index(true, pred),
            adjusted_rand_score(true, pred),
        )

    def test_pairwise_f_matches_brute_force(self) -> None:
        rng = np.random.default_rng(1)
        true, pred = rng.integers(0, 3, 40), rng.integers(0, 4, 40)
        for beta in (0.5, 1.0, 2.0):
            with self.subTest(beta=beta):
                self.assertAlmostEqual(
                    self.ev.f_measure(true, pred, beta=beta),
                    brute_force_pairwise_f(true, pred, beta),
                )

    def test_f_measure_edge_cases(self) -> None:
        singletons = np.arange(5)
        one_group = np.zeros(5, dtype=int)
        self.assertEqual(self.ev.f_measure(singletons, singletons), 1.0)
        self.assertEqual(self.ev.f_measure(one_group, singletons), 0.0)
        self.assertEqual(self.ev.f_measure(singletons, one_group), 0.0)

    def test_f_measure_rejects_bad_beta(self) -> None:
        for beta in (0, -1.0, float("nan"), float("inf")):
            with self.subTest(beta=beta), self.assertRaises(ValueError):
                self.ev.f_measure(np.array([0, 1]), np.array([0, 1]), beta=beta)
        for bad_beta in ("1", True):
            with self.subTest(beta=bad_beta), self.assertRaises(TypeError):
                self.ev.f_measure(
                    np.array([0, 1]),
                    np.array([0, 1]),
                    beta=bad_beta,  # type: ignore[arg-type]
                )

    def test_confusion_matrix_orientation(self) -> None:
        true = np.array([0, 0, 1, 1, 1])
        pred = np.array([3, -1, 3, 4, 4])
        m, t_order, p_order = self.ev.confusion_matrix(true, pred)
        self.assertEqual(m.dtype, np.int64)
        self.assertEqual(m.shape, (2, 3))
        self.assertEqual(t_order, [0, 1])
        self.assertEqual(p_order, [-1, 3, 4])
        self.assertIsInstance(t_order, list)
        self.assertIsInstance(p_order, list)
        self.assertEqual(m.tolist(), [[1, 1, 0], [0, 1, 2]])
        self.assertEqual(m.sum(), 5)

    # ----------------------------------------------------------------- #
    # DBSCAN noise & no-noise fast-path parity
    # ----------------------------------------------------------------- #
    def test_noise_counted_as_group_for_external_metrics(self) -> None:
        pred = self.y.copy()
        pred[:10] = -1
        res = self.ev.evaluate(self.X, pred, self.y)
        self.assertEqual(res.metrics["n_noise"], 10)
        self.assertEqual(res.metrics["n_clusters"], 3)
        self.assertAlmostEqual(res.metrics["ari"], adjusted_rand_score(self.y, pred))
        self.assertLess(res.metrics["ari"], 1.0)
        self.assertAlmostEqual(res.metrics["ari_no_noise"], 1.0)
        self.assertAlmostEqual(res.metrics["purity_no_noise"], 1.0)
        self.assertAlmostEqual(res.metrics["f_measure_no_noise"], 1.0)
        self.assertEqual(res.metadata["n_noise_excluded_from_internal"], 10)
        self.assertIn(-1, res.metadata["confusion_matrix"]["predicted_label_order"])

    def test_no_noise_fast_path_matches_direct_evaluation(self) -> None:
        rng = np.random.default_rng(7)
        pred = rng.integers(0, 4, size=len(self.y))
        # Make entire class 0 be predicted as noise to test zero-row class slice.
        pred[self.y == 0] = -1
        pred[:5] = -1
        res = self.ev.evaluate(self.X, pred, self.y)
        keep = pred != -1
        direct = self.ev.evaluate(self.X[keep], pred[keep], self.y[keep])
        self.assertAlmostEqual(res.metrics["ari_no_noise"], direct.metrics["ari"])
        self.assertAlmostEqual(res.metrics["purity_no_noise"], direct.metrics["purity"])
        self.assertAlmostEqual(
            res.metrics["f_measure_no_noise"], direct.metrics["f_measure"]
        )

    def test_object_dtype_noise_labels_are_recognized(self) -> None:
        pred_int = self.y.copy()
        pred_int[:8] = -1
        pred_obj = np.array(pred_int.tolist(), dtype=object)
        res_int = self.ev.evaluate(self.X, pred_int, self.y)
        res_obj = self.ev.evaluate(self.X, pred_obj, self.y)
        self.assertEqual(res_obj.metrics["n_noise"], 8)
        self.assertEqual(res_obj.metrics["n_clusters"], 3)
        for key in ALL_KEYS:
            self.assertAlmostEqual(res_obj.metrics[key], res_int.metrics[key])
        self.assertAlmostEqual(
            self.ev.davies_bouldin_index(self.X, pred_obj),
            self.ev.davies_bouldin_index(self.X, pred_int),
        )

    def test_standalone_internal_metrics_match_evaluate(self) -> None:
        pred = self.y.copy()
        pred[:10] = -1
        metrics = self.ev.evaluate(self.X, pred).metrics
        self.assertAlmostEqual(self.ev.silhouette_index(self.X, pred), metrics["silhouette"])
        self.assertAlmostEqual(
            self.ev.calinski_harabasz_index(self.X, pred), metrics["calinski_harabasz"]
        )
        self.assertAlmostEqual(self.ev.davies_bouldin_index(self.X, pred), metrics["davies_bouldin"])
        one_cluster = np.zeros(len(self.y), dtype=int)
        self.assertTrue(math.isnan(self.ev.silhouette_index(self.X, one_cluster)))
        self.assertTrue(math.isnan(self.ev.calinski_harabasz_index(self.X, one_cluster)))
        with self.assertRaises(ValueError):
            self.ev.silhouette_index(self.X, pred[:-1])

    def test_dbi_excludes_noise(self) -> None:
        pred = self.y.copy()
        pred[:10] = -1
        keep = pred != -1
        self.assertAlmostEqual(
            self.ev.davies_bouldin_index(self.X, pred),
            davies_bouldin_score(self.X[keep], pred[keep]),
        )

    def test_all_noise(self) -> None:
        pred = np.full(len(self.y), -1)
        res = self.ev.evaluate(self.X, pred, self.y)
        self.assertEqual(res.metrics["n_clusters"], 0)
        for key in INTERNAL_KEYS + (
            "ari_no_noise",
            "purity_no_noise",
            "f_measure_no_noise",
        ):
            self.assertTrue(math.isnan(res.metrics[key]))
        self.assertFalse(math.isnan(res.metrics["ari"]))

    # ----------------------------------------------------------------- #
    # Undefined internal metrics
    # ----------------------------------------------------------------- #
    def test_single_cluster_internal_metrics_are_nan(self) -> None:
        pred = np.zeros(len(self.y), dtype=int)
        self.assertTrue(math.isnan(self.ev.davies_bouldin_index(self.X, pred)))
        res = self.ev.evaluate(self.X, pred, self.y)
        for key in INTERNAL_KEYS:
            self.assertTrue(math.isnan(res.metrics[key]))

    def test_one_cluster_plus_noise_dbi_is_nan(self) -> None:
        pred = np.where(self.y == 0, -1, 0)
        self.assertTrue(math.isnan(self.ev.davies_bouldin_index(self.X, pred)))

    def test_every_point_own_cluster_internal_nan(self) -> None:
        X = np.random.default_rng(0).normal(size=(6, 2))
        self.assertTrue(math.isnan(self.ev.davies_bouldin_index(X, np.arange(6))))

    def test_no_true_labels_gives_nan_external(self) -> None:
        res = self.ev.evaluate(self.X, self.y)
        self.assertEqual(set(res.metrics), ALL_KEYS)
        for key in EXTERNAL_KEYS:
            self.assertTrue(math.isnan(res.metrics[key]))
        self.assertFalse(math.isnan(res.metrics["davies_bouldin"]))
        self.assertNotIn("confusion_matrix", res.metadata)
        self.assertFalse(res.metadata["labels_true_available"])

    def test_silhouette_sampled_on_large_input(self) -> None:
        ev = ClusteringEvaluator()
        ev.SILHOUETTE_MAX_SAMPLES = 50
        a = ev.evaluate(self.X, self.y).metrics["silhouette"]
        b = ev.evaluate(self.X, self.y).metrics["silhouette"]
        self.assertEqual(a, b)
        self.assertGreaterEqual(a, -1.0)
        self.assertLessEqual(a, 1.0)

    # ----------------------------------------------------------------- #
    # Input validation and immutability
    # ----------------------------------------------------------------- #
    def test_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            self.ev.evaluate(self.X, self.y[:-1], self.y)
        with self.assertRaises(ValueError):
            self.ev.evaluate(self.X, self.y, self.y[:-1])
        with self.assertRaises(ValueError):
            self.ev.purity(self.y, self.y[:-1])

    def test_invalid_inputs_raise_value_error(self) -> None:
        cases = [
            (np.zeros(5), np.zeros(5)),
            (np.zeros((0, 2)), np.zeros(0)),
            (np.zeros((3, 2)), np.zeros((3, 1))),
            (np.array([[0.0, np.nan], [1.0, 1.0]]), np.array([0, 1])),
            (np.array([[0.0, np.inf], [1.0, 1.0]]), np.array([0, 1])),
            (np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([0.0, float("inf")])),
            (
                np.array([[0.0, 0.0], [1.0, 1.0]]),
                np.array([None, "a"], dtype=object),
            ),
            (
                np.array([[0.0, 0.0], [1.0, 1.0]]),
                np.array([float("nan"), "a"], dtype=object),
            ),
        ]
        for X, labels in cases:
            with (
                self.subTest(X_shape=np.shape(X), labels=labels),
                self.assertRaises(ValueError),
            ):
                self.ev.evaluate(X, labels)

    def test_non_numeric_and_complex_X_raise_type_error(self) -> None:
        for bad_X in (
            None,
            np.array([["a", "b"], ["c", "d"]]),
            np.array([[1 + 2j, 3.0], [4.0, 5.0]]),
        ):
            with self.subTest(bad_X=bad_X), self.assertRaises(TypeError):
                self.ev.evaluate(bad_X, np.array([0, 1]))

    def test_inputs_not_mutated(self) -> None:
        pred = self.y.copy()
        pred[:5] = -1
        X0, y0, p0 = self.X.copy(), self.y.copy(), pred.copy()
        self.ev.evaluate(self.X, pred, self.y)
        self.ev.confusion_matrix(self.y, pred)
        self.ev.f_measure(self.y, pred)
        self.ev.davies_bouldin_index(self.X, pred)
        np.testing.assert_array_equal(self.X, X0)
        np.testing.assert_array_equal(self.y, y0)
        np.testing.assert_array_equal(pred, p0)

    # ----------------------------------------------------------------- #
    # Aggregation
    # ----------------------------------------------------------------- #
    def test_aggregate_mean_std_ddof0(self) -> None:
        runs = [
            EvaluationResult(
                {"ari": 0.2, "davies_bouldin": 1.0}, {"execution_time_seconds": 1.0}
            ),
            EvaluationResult(
                {"ari": 0.4, "davies_bouldin": float("nan")},
                {"execution_time_seconds": 3.0},
            ),
            EvaluationResult(
                {"ari": 0.6, "davies_bouldin": 3.0}, {"execution_time_seconds": 2.0}
            ),
        ]
        agg = self.ev.aggregate_results(runs)
        self.assertAlmostEqual(agg.metrics["ari_mean"], 0.4)
        self.assertAlmostEqual(
            agg.metrics["ari_std"], float(np.std([0.2, 0.4, 0.6], ddof=0))
        )
        self.assertAlmostEqual(agg.metrics["davies_bouldin_mean"], 2.0)
        self.assertAlmostEqual(agg.metrics["davies_bouldin_std"], 1.0)
        self.assertAlmostEqual(agg.metrics["execution_time_seconds_mean"], 2.0)
        self.assertAlmostEqual(
            agg.metrics["execution_time_seconds_std"], float(np.std([1, 3, 2], ddof=0))
        )
        self.assertEqual(agg.metadata["n_runs"], 3)
        self.assertEqual(agg.metadata["n_valid_runs_per_metric"]["davies_bouldin"], 2)
        self.assertIn("aggregation", agg.metadata)

    def test_aggregate_all_nan(self) -> None:
        runs = [EvaluationResult({"ari": float("nan")}) for _ in range(3)]
        agg = self.ev.aggregate_results(runs)
        self.assertTrue(math.isnan(agg.metrics["ari_mean"]))
        self.assertTrue(math.isnan(agg.metrics["ari_std"]))
        self.assertNotIn("execution_time_seconds_mean", agg.metrics)

    def test_aggregate_does_not_invent_missing_values(self) -> None:
        runs = [
            EvaluationResult({"ari": 0.5, "purity": 0.9}),
            EvaluationResult({"ari": 0.7}),
        ]
        agg = self.ev.aggregate_results(runs)
        self.assertAlmostEqual(agg.metrics["purity_mean"], 0.9)
        self.assertEqual(agg.metadata["runs_missing_metric"], {"purity": 1})

    def test_aggregate_real_evaluations(self) -> None:
        runs = []
        for seed in range(4):
            pred = np.random.default_rng(seed).permutation(self.y)
            r = self.ev.evaluate(self.X, pred, self.y)
            r.metadata["execution_time_seconds"] = 0.01 * (seed + 1)
            runs.append(r)
        agg = self.ev.aggregate_results(runs)
        for key in ALL_KEYS:
            self.assertIn(f"{key}_mean", agg.metrics)
            self.assertIn(f"{key}_std", agg.metrics)

    def test_aggregate_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            self.ev.aggregate_results([])
        with self.assertRaises(TypeError):
            self.ev.aggregate_results([{"ari": 0.1}])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            self.ev.aggregate_results([EvaluationResult({"ari": True})])  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
