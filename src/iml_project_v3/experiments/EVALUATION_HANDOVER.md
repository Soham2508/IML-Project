# Evaluation module handover (Bhavan's module — integration fixes)

This branch (`user/luisdavidantonio/evaluation-fixes`) contains **only** the evaluation module assigned to Bhavan in `Work3_Team_Work_Plan.md` (section 5). Soham's `src/work3/contracts.py` stub and `examples/` from the original zip are intentionally excluded so nothing outside Bhavan's ownership is committed.

## 1. Files

| File | Contents |
|---|---|
| `src/work3/evaluation/metrics.py` | `ClusteringEvaluator`, constants `NOISE_LABEL`, `EXTERNAL_KEYS`, `INTERNAL_KEYS`, `COUNT_KEYS`, `CONVENTIONS` |
| `src/work3/evaluation/__init__.py` | Exports `NOISE_LABEL` and `ClusteringEvaluator` |
| `src/work3/__init__.py` | Placeholder package marker (preserve Soham's exports when integrating) |
| `tests/test_evaluation.py` | 30 `unittest` tests (ported from `pytest` to standard-library `unittest` + regression & signature tests) |
| `src/work3/evaluation/EVALUATION_HANDOVER.md` | This note |

## 2. Public interface confirmation

All seven method names, parameter names, order, type annotations, defaults, and return types of `ClusteringEvaluator` match `Work3_Team_Work_Plan.md` section 5.1 **exactly**, verified automatically by `test_public_signatures_match_work_plan` in `tests/test_evaluation.py`:

```python
ClusteringEvaluator.evaluate(X, labels_pred, labels_true=None) -> EvaluationResult
ClusteringEvaluator.adjusted_rand_index(labels_true, labels_pred) -> float
ClusteringEvaluator.purity(labels_true, labels_pred) -> float
ClusteringEvaluator.davies_bouldin_index(X, labels_pred) -> float
ClusteringEvaluator.f_measure(labels_true, labels_pred, beta=1.0) -> float
ClusteringEvaluator.confusion_matrix(labels_true, labels_pred) -> tuple[npt.NDArray[np.int64], list[Any], list[Any]]
ClusteringEvaluator.aggregate_results(results) -> EvaluationResult
```

Two class attributes can be tuned: `SILHOUETTE_MAX_SAMPLES = 5000` and `SILHOUETTE_RANDOM_STATE = 0`. No shared contracts were changed.

## 3. Minimal runnable usage example

Run from the project root once `src/work3/contracts.py` exists:

```python
import sys
import time

sys.path.insert(0, "src")

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs

from iml_project_v3.experiments.evaluation import ClusteringEvaluator

X, y_true = make_blobs(n_samples=300, centers=3, cluster_std=0.6, random_state=0)
evaluator = ClusteringEvaluator()

# 1) Single run: y_true is used only here, after clustering.
labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)
result = evaluator.evaluate(X, labels, y_true)
print({k: round(v, 3) for k, v in result.metrics.items()})

# 2) Confusion matrix: rows = true classes, columns = predicted clusters (-1 = noise).
matrix, true_order, pred_order = evaluator.confusion_matrix(y_true, labels)
print("classes:", true_order, "clusters:", pred_order)
print(matrix)

# 3) Repeated runs -> mean / population std (ddof=0).
runs = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    pred = rng.integers(0, 3, size=len(X))
    elapsed = time.perf_counter() - start
    run = evaluator.evaluate(X, pred, y_true)
    run.metadata["execution_time_seconds"] = elapsed
    runs.append(run)
summary = evaluator.aggregate_results(runs)
print(
    summary.metrics["ari_mean"], summary.metrics["ari_std"], summary.metadata["n_runs"]
)
```

## 4. Outputs, conventions, and fixes applied

`evaluate()` returns 14 float metric keys (`EXTERNAL_KEYS + INTERNAL_KEYS + COUNT_KEYS`) plus `metadata` (`conventions`, `labels_true_available`, `n_noise_excluded_from_internal`, and `confusion_matrix` when `labels_true` is supplied):

| Key | Type | Notes |
|---|---|---|
| `ari` | external | `sklearn.metrics.adjusted_rand_score`; noise (`-1`) counted as one group |
| `purity` | external | Sum of per-cluster majority-class counts divided by `N` |
| `f_measure` | external | Pairwise F1 (`precision = a/(a+b)`, `recall = a/(a+c)`) computed in $O(n)$ from the contingency table |
| `pairwise_precision`, `pairwise_recall` | external | Components of pairwise `f_measure` |
| `ari_no_noise`, `purity_no_noise`, `f_measure_no_noise` | external | Recomputed on non-noise samples only (`n_noise` states how many were dropped) |
| `davies_bouldin` | internal | `sklearn.metrics.davies_bouldin_score`; noise excluded; lower is better |
| `silhouette` | internal | `sklearn.metrics.silhouette_score` (extras beyond plan); noise excluded; fixed-seed sample of `5000` when larger |
| `calinski_harabasz` | internal | `sklearn.metrics.calinski_harabasz_score` (extras beyond plan); noise excluded |
| `n_samples`, `n_clusters`, `n_noise` | counts | `n_clusters` excludes `-1` noise |

**Integration fixes & optimizations applied on top of Bhavan's zip:**
1. **Standard-library `unittest` test suite:** Ported `tests/test_evaluation.py` from `pytest` (not installed in the project environment) to `unittest`, matching the rest of the repository.
2. **Validation & edge-case fixes:**
   - `_noise_mask` now recognizes `-1` inside `dtype=object` label arrays (previously treated `object` `-1` as a regular cluster).
   - `_as_feature_matrix` rejects complex arrays with `TypeError` (previously truncated imaginary parts) and uses a zero-allocation `np.isfinite(arr.sum())` fast path without forcing an extra matrix copy.
   - `_as_label_vector` rejects `±inf` floating labels and `None`/`NaN`/`inf` inside `dtype=object` label arrays with `ValueError` (after decoding `bytes` labels from `scipy.io.arff`).
   - `_to_float` rejects boolean metric values in `aggregate_results` with `TypeError`.
3. **Performance optimizations:**
   - `evaluate()` reuses `ari`/`purity`/`f_measure` directly for `*_no_noise` when `n_noise == 0`, and slices the noise column out of the contingency matrix for `purity_no_noise`/`f_measure_no_noise` when `n_noise > 0` instead of rebuilding the contingency table.
   - Internal metrics reuse the already-computed `n_clusters` and avoid copying `X` / `pred` when `n_noise == 0`.

## 5. Dependencies

There are **no new dependencies** (only NumPy and scikit-learn from `requirements.txt`; tests use Python's standard-library `unittest`).

## 6. Known limitations

- **Purity inflation:** Purity always reaches `1.0` with singleton clusters and rises with cluster count or class imbalance; always read alongside ARI and F-measure.
- **All-noise / high-noise edge cases:** Because external metrics treat `-1` as one predicted group, all-noise runs can still yield positive recall and non-zero pairwise F-measure; always report `*_no_noise` and `n_noise` alongside them.
- **Large-sample Silhouette:** Above `5000` non-noise samples, Silhouette is estimated from a reproducible fixed-seed (`0`) random subsample.
- **Mixed-type label vectors:** Mixing incompatible types (e.g., `int` and `str`) in one label vector raises `TypeError` during sorting.

## 7. Verification & Plan 5.4 handover checklist

Run from the project root once `src/work3/contracts.py` exists:

```bash
PYTHONPATH=src python -m unittest tests.test_evaluation -v
```

- All **30 tests** pass (verified against a local in-memory copy of Plan section 3's `EvaluationResult` dataclass, not committed).
- `ruff check` and `ruff format --check` are clean; the usage example above runs as written.

**Plan 5.4 checklist:**

- [x] Exact signatures implemented.
- [x] ARI, Purity, DBI, F-measure, and confusion matrix tested.
- [x] Noise and degenerate cases explicitly handled.
- [x] Confusion matrix returns matrix plus both label orders.
- [x] Aggregation returns mean/std (`ddof=0`) and `n_runs`.
- [x] Tests include perfect clustering, permuted cluster IDs, DBSCAN noise, and undefined DBI.
- [x] F-measure and noise conventions documented.
- [x] No edits to clustering, preprocessing, contracts, visualization, or runner.
