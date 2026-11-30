"""Clustering evaluation for Work 3 (owner: Bhavan).

The ``ClusteringEvaluator`` turns predicted cluster labels (and, when
available, the ground-truth classes) into the scalar metrics, confusion
matrix and repeated-run statistics used in the report.

Conventions (also stored in ``EvaluationResult.metadata["conventions"]``)
------------------------------------------------------------------------
* Cluster IDs are arbitrary. No metric assumes cluster ``k`` means class ``k``.
* DBSCAN noise is the predicted label ``-1``.
    - External metrics (ARI, Purity, F-measure) treat noise as one extra
      predicted group. No sample is dropped silently.
    - Extra ``*_no_noise`` metrics recompute the external scores on the
      non-noise samples only; ``n_noise`` states how many were excluded.
    - Internal metrics (Davies-Bouldin, Silhouette, Calinski-Harabasz) are
      computed on the non-noise samples only.
* F-measure is the **pairwise** F-beta (pair-counting, as in the session 3
  slides). Over all unordered sample pairs:
      TP = pairs in the same class AND the same cluster        (a)
      precision = TP / pairs in the same cluster               a / (a + b)
      recall    = TP / pairs in the same class                 a / (a + c)
      F_beta = (1 + beta^2) * P * R / (beta^2 * P + R)
  Computed from the contingency table in O(n), never O(n^2).
* Undefined values are ``float("nan")``: internal metrics with fewer than
  two clusters (or as many clusters as samples), and every external metric
  when ``labels_true`` is ``None``. The metric keys are always present, so
  result tables keep the same columns for every run.
* Lower is better for Davies-Bouldin; higher is better for all other scores.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from iml_project_v3.core.contracts import EvaluationResult

NOISE_LABEL = -1

# Metric keys returned by ``evaluate`` (fixed order, always present).
EXTERNAL_KEYS = (
    "ari",
    "purity",
    "f_measure",
    "pairwise_precision",
    "pairwise_recall",
    "ari_no_noise",
    "purity_no_noise",
    "f_measure_no_noise",
)
INTERNAL_KEYS = ("davies_bouldin", "silhouette", "calinski_harabasz")
COUNT_KEYS = ("n_samples", "n_clusters", "n_noise")

CONVENTIONS: dict[str, str] = {
    "noise_label": "-1",
    "external_metrics_noise": "noise (-1) counted as one predicted group",
    "no_noise_metrics": "external metrics recomputed on non-noise samples; "
    "n_noise samples excluded",
    "internal_metrics_noise": "noise samples excluded before computing DBI, "
    "silhouette and Calinski-Harabasz",
    "f_measure": "pairwise F-beta (beta=1 in evaluate): precision=a/(a+b), "
    "recall=a/(a+c) over unordered sample pairs",
    "undefined": "NaN",
    "silhouette_sampling": "silhouette computed on a fixed-seed random sample "
    "when more than SILHOUETTE_MAX_SAMPLES non-noise samples",
}


class ClusteringEvaluator:
    """External and internal clustering validation metrics.

    Stateless: one instance can evaluate any number of runs. Inputs are never
    modified.
    """

    #: Silhouette is O(n^2); above this many points it is estimated on a sample.
    SILHOUETTE_MAX_SAMPLES: int = 5000
    #: Seed for the silhouette sample, so repeated evaluations are identical.
    SILHOUETTE_RANDOM_STATE: int = 0

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #
    def evaluate(
        self,
        X: npt.NDArray[np.float64],
        labels_pred: npt.NDArray[Any],
        labels_true: npt.NDArray[Any] | None = None,
    ) -> EvaluationResult:
        """Compute every metric for one clustering run.

        Args:
            X: Feature matrix used for clustering, shape ``(n_samples, n_features)``.
            labels_pred: Predicted cluster IDs, shape ``(n_samples,)``; ``-1`` = noise.
            labels_true: Ground-truth classes, same length, or ``None``.

        Returns:
            ``EvaluationResult`` whose ``metrics`` always contain the keys in
            ``EXTERNAL_KEYS + INTERNAL_KEYS + COUNT_KEYS``. ``metadata`` holds
            the conventions, the noise count and (if ``labels_true`` is given)
            the confusion matrix as JSON-friendly lists.
        """
        X_arr = _as_feature_matrix(X)
        pred = _as_label_vector(labels_pred, "labels_pred")
        n_samples = X_arr.shape[0]
        _check_same_length(n_samples, pred, "labels_pred", "X rows")
        true = None
        if labels_true is not None:
            true = _as_label_vector(labels_true, "labels_true")
            _check_same_length(n_samples, true, "labels_true", "X rows")

        noise = _noise_mask(pred)
        n_noise = int(noise.sum())
        pred_in = pred if n_noise == 0 else pred[~noise]
        cluster_ids = np.unique(pred_in)
        n_clusters = int(cluster_ids.size)
        metrics: dict[str, float] = {}
        metadata: dict[str, Any] = {
            "conventions": dict(CONVENTIONS),
            "n_noise_excluded_from_internal": n_noise,
            "labels_true_available": true is not None,
        }

        # External metrics --------------------------------------------------
        if true is None:
            for key in EXTERNAL_KEYS:
                metrics[key] = float("nan")
        else:
            matrix, true_order, pred_order = _contingency(true, pred)
            precision, recall = _pairwise_precision_recall(matrix)
            metrics["ari"] = float(adjusted_rand_score(true, pred))
            metrics["purity"] = _purity_from_matrix(matrix)
            metrics["f_measure"] = _f_beta(precision, recall, 1.0)
            metrics["pairwise_precision"] = precision
            metrics["pairwise_recall"] = recall

            if n_noise == 0:
                metrics["ari_no_noise"] = metrics["ari"]
                metrics["purity_no_noise"] = metrics["purity"]
                metrics["f_measure_no_noise"] = metrics["f_measure"]
            elif n_noise == n_samples:
                metrics["ari_no_noise"] = float("nan")
                metrics["purity_no_noise"] = float("nan")
                metrics["f_measure_no_noise"] = float("nan")
            else:
                noise_cols = [
                    j
                    for j, val in enumerate(pred_order)
                    if _is_noise_value(val, pred.dtype)
                ]
                m_kept = np.delete(matrix, noise_cols, axis=1)
                p_kept, r_kept = _pairwise_precision_recall(m_kept)
                keep = ~noise
                metrics["ari_no_noise"] = float(
                    adjusted_rand_score(true[keep], pred_in)
                )
                metrics["purity_no_noise"] = _purity_from_matrix(m_kept)
                metrics["f_measure_no_noise"] = _f_beta(p_kept, r_kept, 1.0)

            metadata["confusion_matrix"] = {
                "matrix": matrix.tolist(),
                "true_label_order": true_order,
                "predicted_label_order": pred_order,
                "rows": "true classes",
                "columns": "predicted clusters (-1 = noise)",
            }

        # Internal metrics (noise excluded) ---------------------------------
        X_in = X_arr if n_noise == 0 else X_arr[~noise]
        metrics["davies_bouldin"] = _internal_score(
            davies_bouldin_score, X_in, pred_in, n_clusters=n_clusters
        )
        metrics["silhouette"] = self._silhouette(X_in, pred_in, n_clusters=n_clusters)
        metrics["calinski_harabasz"] = _internal_score(
            calinski_harabasz_score, X_in, pred_in, n_clusters=n_clusters
        )

        # Counts (floats so they aggregate like any other metric) -----------
        metrics["n_samples"] = float(n_samples)
        metrics["n_clusters"] = float(n_clusters)
        metrics["n_noise"] = float(n_noise)

        return EvaluationResult(metrics=metrics, metadata=metadata)

    # ------------------------------------------------------------------ #
    # Individual metrics
    # ------------------------------------------------------------------ #
    def adjusted_rand_index(
        self,
        labels_true: npt.NDArray[Any],
        labels_pred: npt.NDArray[Any],
    ) -> float:
        """Adjusted Rand Index (``sklearn.metrics.adjusted_rand_score``).

        Noise (``-1``) is treated as one predicted group. Range is about
        [-0.5, 1]; 1 means identical partitions, about 0 means chance level.
        """
        true, pred = _validated_pair(labels_true, labels_pred)
        return float(adjusted_rand_score(true, pred))

    def purity(
        self,
        labels_true: npt.NDArray[Any],
        labels_pred: npt.NDArray[Any],
    ) -> float:
        """Purity = (1/N) * sum over clusters of the cluster's majority-class count.

        Noise (``-1``) counts as one predicted group. Range is (0, 1].
        Purity rises with more clusters (all singletons give 1.0), so read it
        together with ARI/F-measure.
        """
        true, pred = _validated_pair(labels_true, labels_pred)
        matrix, _, _ = _contingency(true, pred)
        return _purity_from_matrix(matrix)

    def davies_bouldin_index(
        self,
        X: npt.NDArray[np.float64],
        labels_pred: npt.NDArray[Any],
    ) -> float:
        """Davies-Bouldin index (``sklearn.metrics.davies_bouldin_score``); lower is better.

        Noise points (``-1``) are removed first. Returns NaN when fewer than two
        non-noise clusters remain or the score is otherwise undefined.
        """
        X_arr = _as_feature_matrix(X)
        pred = _as_label_vector(labels_pred, "labels_pred")
        _check_same_length(X_arr.shape[0], pred, "labels_pred", "X rows")
        noise = _noise_mask(pred)
        if not np.any(noise):
            return _internal_score(davies_bouldin_score, X_arr, pred)
        keep = ~noise
        return _internal_score(davies_bouldin_score, X_arr[keep], pred[keep])

    def f_measure(
        self,
        labels_true: npt.NDArray[Any],
        labels_pred: npt.NDArray[Any],
        beta: float = 1.0,
    ) -> float:
        """Pairwise F-beta measure (pair-counting convention, see module docstring).

        Noise (``-1``) counts as one predicted group. Returns 1.0 when both
        partitions put every sample in its own group, and 0.0 when no pair is
        grouped together in both partitions.

        Raises:
            ValueError: if ``beta`` is not a positive finite number.
        """
        if isinstance(beta, (bool, np.bool_)) or not isinstance(
            beta, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                f"beta must be a positive number, got {type(beta).__name__}"
            )
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError(f"beta must be positive and finite, got {beta}")
        true, pred = _validated_pair(labels_true, labels_pred)
        matrix, _, _ = _contingency(true, pred)
        precision, recall = _pairwise_precision_recall(matrix)
        return _f_beta(precision, recall, float(beta))

    def confusion_matrix(
        self,
        labels_true: npt.NDArray[Any],
        labels_pred: npt.NDArray[Any],
    ) -> tuple[npt.NDArray[np.int64], list[Any], list[Any]]:
        """Contingency table of true classes (rows) vs predicted clusters (columns).

        Returns:
            ``(matrix, true_label_order, predicted_label_order)`` where
            ``matrix[i, j]`` counts samples of class ``true_label_order[i]``
            assigned to cluster ``predicted_label_order[j]``. Both orders are
            sorted Python lists; noise ``-1`` appears as a normal column.
            Cluster IDs are not class IDs.
        """
        true, pred = _validated_pair(labels_true, labels_pred)
        return _contingency(true, pred)

    # ------------------------------------------------------------------ #
    # Repeated runs
    # ------------------------------------------------------------------ #
    def aggregate_results(
        self,
        results: list[EvaluationResult],
    ) -> EvaluationResult:
        """Mean and population std (ddof=0) of each metric across runs.

        For every metric key found in any run it returns ``<key>_mean`` and
        ``<key>_std``, ignoring NaN values only; if all values are NaN, both are
        NaN. If runs carry ``metadata["execution_time_seconds"]`` it also returns
        ``execution_time_seconds_mean`` / ``_std``. Metadata records ``n_runs``,
        the convention, and how many runs gave a valid value for each metric.
        No value is invented for a run that lacks a metric.
        """
        if not isinstance(results, (list, tuple)):
            raise TypeError("results must be a list of EvaluationResult objects")
        if len(results) == 0:
            raise ValueError("results must contain at least one EvaluationResult")
        for i, res in enumerate(results):
            if not isinstance(res, EvaluationResult):
                raise TypeError(
                    f"results[{i}] is {type(res).__name__}, expected EvaluationResult"
                )

        keys: list[str] = []
        seen_keys: set[str] = set()
        for res in results:
            for key in res.metrics:
                if key not in seen_keys:
                    seen_keys.add(key)
                    keys.append(key)

        metrics: dict[str, float] = {}
        n_valid: dict[str, int] = {}
        n_missing: dict[str, int] = {}
        for key in keys:
            values = [
                _to_float(res.metrics[key], key)
                for res in results
                if key in res.metrics
            ]
            mean, std, valid = _nan_mean_std(values)
            metrics[f"{key}_mean"] = mean
            metrics[f"{key}_std"] = std
            n_valid[key] = valid
            missing = len(results) - len(values)
            if missing:
                n_missing[key] = missing

        metadata: dict[str, Any] = {
            "n_runs": len(results),
            "aggregation": "mean and population std (ddof=0) over runs; NaN values "
            "ignored; NaN if every run is NaN",
            "n_valid_runs_per_metric": n_valid,
        }
        if n_missing:
            metadata["runs_missing_metric"] = n_missing

        times = [
            _to_float(res.metadata["execution_time_seconds"], "execution_time_seconds")
            for res in results
            if "execution_time_seconds" in res.metadata
        ]
        if times:
            mean, std, valid = _nan_mean_std(times)
            metrics["execution_time_seconds_mean"] = mean
            metrics["execution_time_seconds_std"] = std
            metadata["n_valid_runs_per_metric"]["execution_time_seconds"] = valid
            if len(times) < len(results):
                metadata["runs_missing_metric"] = {
                    **metadata.get("runs_missing_metric", {}),
                    "execution_time_seconds": len(results) - len(times),
                }

        return EvaluationResult(metrics=metrics, metadata=metadata)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _silhouette(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        *,
        n_clusters: int | None = None,
    ) -> float:
        n = X.shape[0]
        sample_size = (
            self.SILHOUETTE_MAX_SAMPLES if n > self.SILHOUETTE_MAX_SAMPLES else None
        )
        return _internal_score(
            silhouette_score,
            X,
            labels,
            n_clusters=n_clusters,
            sample_size=sample_size,
            random_state=self.SILHOUETTE_RANDOM_STATE,
        )


# ---------------------------------------------------------------------- #
# Module-level helpers (private)
# ---------------------------------------------------------------------- #
def _as_feature_matrix(X: Any) -> np.ndarray:
    if X is None:
        raise TypeError("X must be a 2-D numeric array, got None")
    try:
        raw = np.asarray(X)
    except Exception as exc:  # pragma: no cover - exotic inputs
        raise TypeError(f"X could not be converted to an array: {exc}") from exc
    if np.iscomplexobj(raw):
        raise TypeError("X must contain real numeric values, got complex values")
    if raw.ndim != 2:
        raise ValueError(
            f"X must be 2-D (n_samples, n_features), got shape {raw.shape}"
        )
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f"X must be non-empty, got shape {raw.shape}")
    if raw.dtype.kind not in "biuf":
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"X must be numeric, got dtype {raw.dtype}") from exc
    else:
        arr = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(arr.sum()) and not np.all(np.isfinite(arr)):
        raise ValueError("X contains NaN or infinite values")
    return arr


def _as_label_vector(labels: Any, name: str) -> np.ndarray:
    if labels is None:
        raise TypeError(f"{name} must be an array, got None")
    arr = np.asarray(labels)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    # ARFF readers (scipy.io.arff) return nominal classes as bytes; sklearn rejects them.
    if arr.dtype.kind == "S" or (
        arr.dtype == object and any(isinstance(v, bytes) for v in arr)
    ):
        arr = np.array(
            [v.decode("utf-8") if isinstance(v, bytes) else v for v in arr],
            dtype=object,
        )
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite labels")
    if arr.dtype == object:
        for v in arr:
            if v is None:
                raise ValueError(f"{name} cannot contain None values")
            if isinstance(v, (float, np.floating)) and not np.isfinite(v):
                raise ValueError(f"{name} contains NaN or infinite labels")
    return arr


def _check_same_length(n: int, labels: np.ndarray, name: str, other: str) -> None:
    if labels.shape[0] != n:
        raise ValueError(
            f"{name} has {labels.shape[0]} elements but {other} has {n}; lengths must match"
        )


def _validated_pair(
    labels_true: Any, labels_pred: Any
) -> tuple[np.ndarray, np.ndarray]:
    true = _as_label_vector(labels_true, "labels_true")
    pred = _as_label_vector(labels_pred, "labels_pred")
    _check_same_length(true.shape[0], pred, "labels_pred", "labels_true")
    return true, pred


def _is_noise_value(value: Any, dtype: np.dtype[Any]) -> bool:
    if dtype.kind in "iuf":
        return (
            not isinstance(value, (bool, np.bool_))
            and isinstance(value, (int, float, np.integer, np.floating))
            and value == NOISE_LABEL
        )
    if dtype == object:
        return (
            not isinstance(value, (bool, np.bool_))
            and isinstance(value, (int, np.integer))
            and int(value) == NOISE_LABEL
        )
    return False


def _noise_mask(labels: np.ndarray) -> np.ndarray:
    """True where the predicted label is the noise label -1 (numeric labels only)."""
    if labels.dtype.kind in "iuf":
        return labels == NOISE_LABEL
    if labels.dtype == object:
        return np.array(
            [
                not isinstance(v, (bool, np.bool_))
                and isinstance(v, (int, np.integer))
                and int(v) == NOISE_LABEL
                for v in labels
            ],
            dtype=bool,
        )
    return np.zeros(labels.shape[0], dtype=bool)


def _contingency(
    true: np.ndarray, pred: np.ndarray
) -> tuple[np.ndarray, list[Any], list[Any]]:
    try:
        true_order, true_idx = np.unique(true, return_inverse=True)
        pred_order, pred_idx = np.unique(pred, return_inverse=True)
    except TypeError as exc:
        raise TypeError(
            "labels must be of one comparable type (e.g. all int or all str)"
        ) from exc
    matrix = np.zeros((true_order.size, pred_order.size), dtype=np.int64)
    np.add.at(matrix, (true_idx.ravel(), pred_idx.ravel()), 1)
    return matrix, true_order.tolist(), pred_order.tolist()


def _purity_from_matrix(matrix: np.ndarray) -> float:
    return float(matrix.max(axis=0).sum() / matrix.sum())


def _comb2(x: np.ndarray) -> int:
    x = x.astype(np.int64)
    return int((x * (x - 1) // 2).sum())


def _pairwise_precision_recall(matrix: np.ndarray) -> tuple[float, float]:
    """Pairwise precision and recall. NaN means 'no pairs in the denominator'."""
    tp = _comb2(matrix)
    pred_pairs = _comb2(matrix.sum(axis=0))
    true_pairs = _comb2(matrix.sum(axis=1))
    precision = tp / pred_pairs if pred_pairs > 0 else float("nan")
    recall = tp / true_pairs if true_pairs > 0 else float("nan")
    return float(precision), float(recall)


def _f_beta(precision: float, recall: float, beta: float) -> float:
    p_nan, r_nan = np.isnan(precision), np.isnan(recall)
    if p_nan and r_nan:
        return 1.0  # both partitions are all singletons: identical
    if p_nan or r_nan:
        return 0.0  # one partition groups pairs that the other never does
    if precision == 0.0 and recall == 0.0:
        return 0.0
    b2 = beta * beta
    return float((1 + b2) * precision * recall / (b2 * precision + recall))


def _internal_score(
    func: Any,
    X: np.ndarray,
    labels: np.ndarray,
    *,
    n_clusters: int | None = None,
    **kwargs: Any,
) -> float:
    n = X.shape[0]
    k = (np.unique(labels).size if n else 0) if n_clusters is None else n_clusters
    if n == 0 or k < 2 or k > n - 1:
        return float("nan")
    try:
        value = float(func(X, labels, **kwargs))
    except ValueError:
        return float("nan")
    return value if np.isfinite(value) else float("nan")


def _to_float(value: Any, key: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"metric '{key}' cannot be a boolean, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"metric '{key}' has non-numeric value {value!r}") from exc


def _nan_mean_std(values: list[float]) -> tuple[float, float, int]:
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return float("nan"), float("nan"), 0
    return float(valid.mean()), float(valid.std(ddof=0)), int(valid.size)
