"""K-Prototypes (assignment task 6) implemented from scratch with NumPy (Huang, 1997).

K-Prototypes clusters data with both numeric and categorical attributes
without one-hot encoding the categorical ones. Each cluster has a prototype
Q = (numeric mean, categorical modes), and the dissimilarity between an
object X and a prototype Q is Huang's equation (5)::

    d(X, Q) = sum_{numeric j} (x_j - q_j)^2  +  gamma * sum_{categorical j} delta(x_j, q_j)

with delta(a, b) = 0 if a == b and 1 otherwise. The cost is
E = sum_i d(X_i, Q_{label(i)}).

* The numeric part is the squared Euclidean distance, minimised by the mean.
* The categorical part is the simple matching dissimilarity (k-modes),
  minimised by the per-attribute mode (Huang 1997, Theorem 1).
* ``gamma`` weights the categorical part against the numeric part. Huang
  suggests the average standard deviation of the numeric attributes as a
  guide; ``gamma=None`` uses exactly that (``gamma_rule`` in the metadata).
  In his simulations (Section 4.2) a suitable gamma lay between sigma/3 and
  2*sigma/3, so the experiment grid also tries fixed values of gamma.
  Numeric attributes should be scaled before clustering (e.g. min-max to
  [0, 1]), otherwise one attribute dominates both terms.

Algorithm (Huang 1997, Section 3)
---------------------------------
1. Select K initial prototypes: K distinct objects drawn at random with
   ``numpy.random.default_rng(seed)``.
2. Allocate each object, in order, to the cluster with the nearest prototype
   and update that prototype after each allocation.
3. Retest every object against the current prototypes. If its nearest
   prototype belongs to another cluster, reallocate it and update both
   prototypes.
4. Repeat 3 until no object changes cluster (or ``max_iter`` passes).

Prototypes are updated incrementally: numeric sums and per-cluster category
frequency tables are kept, so an update costs O(p + q) instead of a full
recomputation (Huang's frequency-based mode update). On ties the current
mode is kept, so prototypes do not oscillate. Each reallocation strictly
lowers E (the object gets closer, and the mean and the mode are the optimal
prototypes for the two changed clusters), so the passes terminate.

An object is never moved out of a cluster of size 1, so clusters do not
become empty during step 3. A cluster can only be empty after step 2 if its
seed was captured by another prototype; step 3 then normally refills it
(the seed has distance 0 to it). If it is still empty at the end, a warning is
recorded and ``n_clusters`` counts only the non-empty clusters.

Input
-----
``X`` is a finite numeric 2-D array. Categorical columns are given by index in
``categorical_features`` and hold any numeric code (e.g. the ARFF nominal
values ``1, 2, 3`` or integer codes from the preprocessor); codes are only
compared for equality, never subtracted. Missing values must be imputed first.

``cluster_prototypes_`` has the shape of ``X``'s rows: numeric means in the
numeric columns and the modal (original) codes in the categorical columns.

Limitations (for the report): the result depends on the initial prototypes
and on the object order of steps 2-3 (only a local optimum is found); gamma
must be chosen; the simple matching measure treats all categories as equally
distant (ordinal attributes lose their order); each pass is O(n * K * (p + q)).

Usage::

    import sys
    sys.path.insert(0, "src")

    from iml_project_v3.core.clustering.kprototypes import KPrototypesClusterer, cost_curve

    model = KPrototypesClusterer(n_clusters=3, categorical_features=[1, 2, 4, 5, 6, 7, 8],
                                 random_state=0)
    labels = model.fit_predict(X)
    curve = cost_curve(X, k_values=range(2, 11), seeds=range(10),
                       categorical_features=[1, 2, 4, 5, 6, 7, 8])

References
----------
Huang, Z. (1997). Clustering large data sets with mixed numeric and
categorical values. In Proceedings of the 1st Pacific-Asia Conference on
Knowledge Discovery and Data Mining, pp. 21-34.

Huang, Z. (1998). Extensions to the k-means algorithm for clustering large
data sets with categorical values. Data Mining and Knowledge Discovery, 2(3),
283-304.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from iml_project_v3.core.clustering.base import BaseClusterer
from iml_project_v3.utils.distances import squared_euclidean_matrix
from iml_project_v3.utils.labels import summarize_labels
from iml_project_v3.utils.statistics import run_k_seed_sweep
from iml_project_v3.utils.validation import (
    as_feature_matrix,
    check_float,
    check_int,
    check_random_state,
    resolve_seed,
)

__all__ = ["ALGORITHM_NAME", "KPrototypesClusterer", "cost_curve", "kprototypes_dissimilarity"]

ALGORITHM_NAME = "KPrototypes"


def _validate_categorical_features(value: Any) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise TypeError("categorical_features must be a sequence of column indices.")
    indices = tuple(check_int("categorical_features index", v, min_value=0) for v in value)
    if len(set(indices)) != len(indices):
        raise ValueError(f"categorical_features has duplicate indices: {list(indices)}.")
    return tuple(sorted(indices))


def kprototypes_dissimilarity(
    X_num: npt.NDArray[np.float64],
    X_cat: npt.NDArray[Any],
    proto_num: npt.NDArray[np.float64],
    proto_cat: npt.NDArray[Any],
    gamma: float,
) -> npt.NDArray[np.float64]:
    """Huang's d(X_i, Q_k) for every object i and prototype k; shape ``(n, K)``.

    Computed prototype by prototype, so the temporary memory is O(n * (p + q))
    instead of an O(n * K * (p + q)) tensor.
    """
    numeric = squared_euclidean_matrix(X_num, proto_num)
    mismatches = np.empty_like(numeric)
    for k in range(proto_cat.shape[0]):
        mismatches[:, k] = (X_cat != proto_cat[k]).sum(axis=1)
    return numeric + gamma * mismatches


@dataclass
class _Run:
    labels: npt.NDArray[np.int64]
    proto_num: npt.NDArray[np.float64]
    proto_cat: npt.NDArray[np.int64]
    cost: float
    cost_numeric: float
    cost_categorical: float
    cost_history: list[float]
    n_iter: int
    converged: bool
    n_moves: int


@dataclass
class _EncodedData:
    """``X`` split into numeric columns and categorical level codes, prepared once per data set."""

    X_num: npt.NDArray[np.float64]
    X_cat: npt.NDArray[np.int64]
    categories: list[npt.NDArray[np.float64]]
    n_levels: list[int]
    distinct_rows: npt.NDArray[np.int64]
    numeric_features: list[int]
    categorical_features: list[int]

    @property
    def n_samples(self) -> int:
        return int(self.X_num.shape[0])

    @property
    def n_features(self) -> int:
        return len(self.numeric_features) + len(self.categorical_features)


def _encode(X_valid: npt.NDArray[np.float64], categorical_features: Sequence[int]) -> _EncodedData:
    n_samples, n_features = X_valid.shape
    cat_idx = list(categorical_features)
    if cat_idx and cat_idx[-1] >= n_features:
        raise ValueError(
            f"categorical_features index {cat_idx[-1]} is out of range for "
            f"X with {n_features} features."
        )
    cat_set = set(cat_idx)
    num_idx = [j for j in range(n_features) if j not in cat_set]
    X_num = np.ascontiguousarray(X_valid[:, num_idx])
    categories: list[npt.NDArray[np.float64]] = []
    X_cat = np.empty((n_samples, len(cat_idx)), dtype=np.int64)
    for cat_pos, col_idx in enumerate(cat_idx):
        levels, codes = np.unique(X_valid[:, col_idx], return_inverse=True)
        categories.append(levels)
        X_cat[:, cat_pos] = codes
    # First occurrence of each distinct object, in np.unique's (sorted-row) order:
    # this order decides which rows a seed draws, so it is kept as is.
    _, distinct_rows = np.unique(
        np.hstack([X_num, X_cat.astype(np.float64)]), axis=0, return_index=True
    )
    return _EncodedData(
        X_num=X_num,
        X_cat=X_cat,
        categories=categories,
        n_levels=[len(levels) for levels in categories],
        distinct_rows=distinct_rows,
        numeric_features=num_idx,
        categorical_features=cat_idx,
    )


class _HuangState:
    """Clusters with incrementally maintained prototypes (sums and category frequencies)."""

    def __init__(
        self,
        X_num: npt.NDArray[np.float64],
        X_cat: npt.NDArray[np.int64],
        n_levels: list[int],
        seed_rows: npt.NDArray[np.int64],
        gamma: float,
    ) -> None:
        k = len(seed_rows)
        self.X_num, self.X_cat, self.gamma = X_num, X_cat, gamma
        self.proto_num = X_num[seed_rows].copy()
        self.proto_cat = X_cat[seed_rows].copy()
        self.sums = np.zeros((k, X_num.shape[1]))
        self.counts = np.zeros(k, dtype=np.int64)
        self.freq = [np.zeros((k, m), dtype=np.int64) for m in n_levels]

    def distances(self, i: int) -> npt.NDArray[np.float64]:
        diff = self.proto_num - self.X_num[i]
        return (diff * diff).sum(axis=1) + self.gamma * (
            self.proto_cat != self.X_cat[i]
        ).sum(axis=1)

    def add(self, i: int, k: int) -> None:
        self.counts[k] += 1
        self.sums[k] += self.X_num[i]
        self.proto_num[k] = self.sums[k] / self.counts[k]
        for cat_pos, table in enumerate(self.freq):
            category_code = self.X_cat[i, cat_pos]
            table[k, category_code] += 1
            if table[k, category_code] > table[k, self.proto_cat[k, cat_pos]]:
                self.proto_cat[k, cat_pos] = category_code

    def remove(self, i: int, k: int) -> None:
        self.counts[k] -= 1
        self.sums[k] -= self.X_num[i]
        self.proto_num[k] = self.sums[k] / self.counts[k]
        for cat_pos, table in enumerate(self.freq):
            category_code = self.X_cat[i, cat_pos]
            table[k, category_code] -= 1
            if category_code == self.proto_cat[k, cat_pos] and table[k, category_code] < table[k].max():
                self.proto_cat[k, cat_pos] = int(np.argmax(table[k]))

    def resync_numeric(self, labels: npt.NDArray[np.int64]) -> None:
        """Recompute the numeric sums exactly, removing float drift from add/remove."""
        self.sums[:] = 0.0
        np.add.at(self.sums, labels, self.X_num)
        filled = self.counts > 0
        self.proto_num[filled] = self.sums[filled] / self.counts[filled, None]

    def cost(self, labels: npt.NDArray[np.int64]) -> tuple[float, float]:
        diff = self.X_num - self.proto_num[labels]
        numeric = float((diff * diff).sum())
        mismatches = float((self.X_cat != self.proto_cat[labels]).sum())
        return numeric, self.gamma * mismatches


def _huang_run(
    X_num: npt.NDArray[np.float64],
    X_cat: npt.NDArray[np.int64],
    n_levels: list[int],
    seed_rows: npt.NDArray[np.int64],
    gamma: float,
    max_iter: int,
) -> _Run:
    n = X_num.shape[0]
    state = _HuangState(X_num, X_cat, n_levels, seed_rows, gamma)
    labels = np.empty(n, dtype=np.int64)

    for i in range(n):  # step 2: allocate with an update after each allocation
        k = int(np.argmin(state.distances(i)))
        state.add(i, k)
        labels[i] = k
    state.resync_numeric(labels)
    history = [sum(state.cost(labels))]

    converged = False
    n_iter = 0
    total_moves = 0
    for iteration in range(1, max_iter + 1):  # steps 3-4: reallocation passes
        moves = 0
        for i in range(n):
            distances = state.distances(i)
            current = int(labels[i])
            best = int(np.argmin(distances))
            if best != current and distances[best] < distances[current] and state.counts[current] > 1:
                state.remove(i, current)
                state.add(i, best)
                labels[i] = best
                moves += 1
        state.resync_numeric(labels)
        history.append(sum(state.cost(labels)))
        n_iter = iteration
        total_moves += moves
        if moves == 0:
            converged = True
            break

    numeric, categorical = state.cost(labels)
    return _Run(
        labels=labels,
        proto_num=state.proto_num,
        proto_cat=state.proto_cat,
        cost=numeric + categorical,
        cost_numeric=numeric,
        cost_categorical=categorical,
        cost_history=history,
        n_iter=n_iter,
        converged=converged,
        n_moves=total_moves,
    )


class KPrototypesClusterer(BaseClusterer):
    """K-Prototypes (Huang 1997) for mixed numeric/categorical data, producing a ``ClusterResult``."""

    _fitted_attributes = ("labels_", "cluster_prototypes_", "cost_", "gamma_", "n_iter_")

    def __init__(
        self,
        n_clusters: int = 3,
        categorical_features: Sequence[int] = (),
        gamma: float | None = None,
        n_init: int = 1,
        max_iter: int = 100,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = check_int("n_clusters", n_clusters, min_value=1)
        self.categorical_features = _validate_categorical_features(categorical_features)
        self.gamma = None if gamma is None else check_float("gamma", gamma, at_least=0.0)
        self.n_init = check_int("n_init", n_init, min_value=1)
        self.max_iter = check_int("max_iter", max_iter, min_value=1)
        self.random_state = check_random_state(random_state)
        self._reset_fit_state()

    def get_params(self) -> dict[str, Any]:
        return {
            "n_clusters": self.n_clusters,
            "categorical_features": list(self.categorical_features),
            "gamma": self.gamma,
            "n_init": self.n_init,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
        }

    def _resolve_gamma(self, X_num: npt.NDArray[np.float64]) -> tuple[float, str, list[str]]:
        if self.gamma is not None:
            return self.gamma, "user-specified", []
        if X_num.shape[1] == 0:
            return 1.0, "1.0 (no numeric attributes: plain k-modes)", []
        gamma = float(X_num.std(axis=0).mean())
        if gamma > 0:
            return gamma, "mean standard deviation of numeric attributes (Huang 1997)", []
        return 1.0, "1.0 (numeric attributes have zero variance)", [
            "All numeric attributes are constant; gamma set to 1.0."
        ]

    def fit(self, X: npt.NDArray[np.float64]) -> KPrototypesClusterer:
        """Cluster ``X``; only the algorithm (encoding, seeding and passes) is timed."""
        self._reset_fit_state()
        X_valid = as_feature_matrix(X)
        start = time.perf_counter()
        encoded = _encode(X_valid, self.categorical_features)
        return self._fit_encoded(encoded, start)

    def _fit_encoded(self, encoded: _EncodedData, start: float | None = None) -> KPrototypesClusterer:
        """Fit on already encoded data; ``start`` is when the timed part began (now if ``None``)."""
        start = time.perf_counter() if start is None else start
        n_samples, n_features = encoded.n_samples, encoded.n_features
        self._validate_cluster_count(self.n_clusters, n_samples)
        if len(encoded.distinct_rows) < self.n_clusters:
            raise ValueError(
                f"n_clusters={self.n_clusters} but X has only {len(encoded.distinct_rows)} "
                "distinct rows; K initial prototypes must be distinct objects."
            )
        seed = resolve_seed(self.random_state)
        gamma, gamma_rule, warnings_list = self._resolve_gamma(encoded.X_num)

        rng = np.random.default_rng(seed)
        runs: list[_Run] = []
        for _ in range(self.n_init):
            seed_rows = rng.choice(encoded.distinct_rows, size=self.n_clusters, replace=False)
            runs.append(_huang_run(
                encoded.X_num, encoded.X_cat, encoded.n_levels, seed_rows, gamma, self.max_iter
            ))
        best_index = min(range(len(runs)), key=lambda r: runs[r].cost)
        best = runs[best_index]
        elapsed = time.perf_counter() - start

        if not best.converged:
            warnings_list.append(
                f"Did not converge within max_iter={self.max_iter} passes; "
                "labels and prototypes are those of the last pass."
            )
        summary = summarize_labels(best.labels)
        if summary.n_clusters < self.n_clusters:
            warnings_list.append(
                f"Only {summary.n_clusters} of {self.n_clusters} clusters are non-empty."
            )

        num_idx, cat_idx = encoded.numeric_features, encoded.categorical_features
        prototypes = np.empty((self.n_clusters, n_features), dtype=np.float64)
        prototypes[:, num_idx] = best.proto_num
        for cat_pos, col_idx in enumerate(cat_idx):
            prototypes[:, col_idx] = encoded.categories[cat_pos][best.proto_cat[:, cat_pos]]

        self.cluster_prototypes_ = prototypes
        self.cost_ = float(best.cost)
        self.gamma_ = gamma
        self.n_iter_ = best.n_iter
        self._build_result(
            ALGORITHM_NAME,
            best.labels.copy(),
            n_features=n_features,
            backend="own NumPy implementation (no clustering library)",
            execution_time=elapsed,
            warnings=warnings_list,
            summary=summary,
            metadata={
                "random_state_used": int(seed),
                "init_method": "random (K distinct objects, Huang 1997)",
                "numeric_features": list(num_idx),
                "categorical_features": list(cat_idx),
                "gamma_used": gamma,
                "gamma_rule": gamma_rule,
                "objective_name": (
                    "Huang cost: squared Euclidean (numeric) + gamma * mismatches (categorical)"
                ),
                "cost": best.cost,
                "cost_numeric": best.cost_numeric,
                "cost_categorical": best.cost_categorical,
                "cost_history": list(best.cost_history),
                "n_iter": best.n_iter,
                "n_moves": best.n_moves,
                "converged": best.converged,
                "n_runs": len(runs),
                "best_run_index": best_index,
                "run_costs": [run.cost for run in runs],
                "cluster_prototypes": prototypes.tolist(),
            },
        )
        return self


def cost_curve(
    X: npt.NDArray[np.float64],
    k_values: Sequence[int],
    seeds: Sequence[int],
    categorical_features: Sequence[int] = (),
    gamma: float | None = None,
    max_iter: int = 100,
) -> dict[str, Any]:
    """Run K-Prototypes for every K and seed; return the cost per K (no labels used).

    Keys, aligned with ``k_values``: ``cost_mean``, ``cost_std`` (ddof=0),
    ``cost_per_seed``; plus ``k_values``, ``seeds`` and ``gamma_used``. The cost
    decreases with K, so look for the elbow and combine it with internal indices.
    ``X`` is validated and encoded once for the whole sweep.
    """
    features = _validate_categorical_features(categorical_features)
    encoded = _encode(as_feature_matrix(X), features)
    gamma_used: list[float] = []

    def run(k: int, seed: int) -> dict[str, float]:
        model = KPrototypesClusterer(
            n_clusters=k,
            categorical_features=features,
            gamma=gamma,
            max_iter=max_iter,
            random_state=seed,
        )._fit_encoded(encoded)
        gamma_used.append(model.gamma_)
        return {"cost": model.cost_}

    sweep = run_k_seed_sweep(k_values, seeds, run, ("cost",))
    return {
        "k_values": sweep.pop("k_values"),
        "seeds": sweep.pop("seeds"),
        "gamma_used": gamma_used[-1],
        **sweep,
    }
