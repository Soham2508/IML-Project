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

import copy
import math
import secrets
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from iml_project_v3.core.clustering.kmeans import _check_int, _validate_feature_matrix
from iml_project_v3.core.contracts import ClusterResult

ALGORITHM_NAME = "KPrototypes"


def _validate_categorical_features(value: Any) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise TypeError("categorical_features must be a sequence of column indices.")
    indices = tuple(_check_int("categorical_features index", v, 0) for v in value)
    if len(set(indices)) != len(indices):
        raise ValueError(f"categorical_features has duplicate indices: {list(indices)}.")
    return tuple(sorted(indices))


def _validate_gamma(gamma: Any) -> float | None:
    if gamma is None:
        return None
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float, np.integer, np.floating)):
        raise TypeError(f"gamma must be a non-negative number or None, got {type(gamma).__name__}.")
    gamma = float(gamma)
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError(f"gamma must be finite and >= 0, got {gamma}.")
    return gamma


def kprototypes_dissimilarity(
    X_num: npt.NDArray[np.float64],
    X_cat: npt.NDArray[Any],
    proto_num: npt.NDArray[np.float64],
    proto_cat: npt.NDArray[Any],
    gamma: float,
) -> npt.NDArray[np.float64]:
    """Huang's d(X_i, Q_k) for every object i and prototype k; shape ``(n, K)``."""
    numeric = ((X_num[:, None, :] - proto_num[None, :, :]) ** 2).sum(axis=2)
    mismatches = (X_cat[:, None, :] != proto_cat[None, :, :]).sum(axis=2)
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
        for j, table in enumerate(self.freq):
            v = self.X_cat[i, j]
            table[k, v] += 1
            if table[k, v] > table[k, self.proto_cat[k, j]]:
                self.proto_cat[k, j] = v

    def remove(self, i: int, k: int) -> None:
        self.counts[k] -= 1
        self.sums[k] -= self.X_num[i]
        self.proto_num[k] = self.sums[k] / self.counts[k]
        for j, table in enumerate(self.freq):
            v = self.X_cat[i, j]
            table[k, v] -= 1
            if v == self.proto_cat[k, j] and table[k, v] < table[k].max():
                self.proto_cat[k, j] = int(np.argmax(table[k]))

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
            d = state.distances(i)
            current = int(labels[i])
            best = int(np.argmin(d))
            if best != current and d[best] < d[current] and state.counts[current] > 1:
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


class KPrototypesClusterer:
    """K-Prototypes (Huang 1997) for mixed numeric/categorical data, producing a ``ClusterResult``."""

    def __init__(
        self,
        n_clusters: int = 3,
        categorical_features: Sequence[int] = (),
        gamma: float | None = None,
        n_init: int = 1,
        max_iter: int = 100,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = _check_int("n_clusters", n_clusters, 1)
        self.categorical_features = _validate_categorical_features(categorical_features)
        self.gamma = _validate_gamma(gamma)
        self.n_init = _check_int("n_init", n_init, 1)
        self.max_iter = _check_int("max_iter", max_iter, 1)
        self.random_state = (
            None if random_state is None else _check_int("random_state", random_state, 0)
        )

        self._result: ClusterResult | None = None
        self.labels_: npt.NDArray[np.int64] | None = None
        self.cluster_prototypes_: npt.NDArray[np.float64] | None = None
        self.cost_: float | None = None
        self.gamma_: float | None = None
        self.n_iter_: int | None = None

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
        self._result = None
        self.labels_ = None
        self.cluster_prototypes_ = None
        self.cost_ = None
        self.gamma_ = None
        self.n_iter_ = None
        X_valid = _validate_feature_matrix(X)
        n_samples, n_features = X_valid.shape

        cat_idx = list(self.categorical_features)
        if cat_idx and cat_idx[-1] >= n_features:
            raise ValueError(
                f"categorical_features index {cat_idx[-1]} is out of range for "
                f"X with {n_features} features."
            )
        num_idx = [j for j in range(n_features) if j not in set(cat_idx)]
        if self.n_clusters > n_samples:
            raise ValueError(
                f"n_clusters={self.n_clusters} is larger than n_samples={n_samples}."
            )

        seed = secrets.randbits(32) if self.random_state is None else self.random_state

        start = time.perf_counter()
        X_num = np.ascontiguousarray(X_valid[:, num_idx])
        categories: list[npt.NDArray[np.float64]] = []
        X_cat = np.empty((n_samples, len(cat_idx)), dtype=np.int64)
        for col, j in enumerate(cat_idx):
            levels, codes = np.unique(X_valid[:, j], return_inverse=True)
            categories.append(levels)
            X_cat[:, col] = codes
        n_levels = [len(levels) for levels in categories]

        _, distinct_rows = np.unique(
            np.hstack([X_num, X_cat.astype(np.float64)]), axis=0, return_index=True
        )
        if len(distinct_rows) < self.n_clusters:
            raise ValueError(
                f"n_clusters={self.n_clusters} but X has only {len(distinct_rows)} "
                "distinct rows; K initial prototypes must be distinct objects."
            )
        gamma, gamma_rule, warnings_list = self._resolve_gamma(X_num)

        rng = np.random.default_rng(seed)
        runs: list[_Run] = []
        for _ in range(self.n_init):
            seed_rows = rng.choice(distinct_rows, size=self.n_clusters, replace=False)
            runs.append(_huang_run(X_num, X_cat, n_levels, seed_rows, gamma, self.max_iter))
        best_index = min(range(len(runs)), key=lambda r: runs[r].cost)
        best = runs[best_index]
        elapsed = time.perf_counter() - start

        if not best.converged:
            warnings_list.append(
                f"Did not converge within max_iter={self.max_iter} passes; "
                "labels and prototypes are those of the last pass."
            )
        sizes = np.bincount(best.labels, minlength=self.n_clusters)
        n_produced = int((sizes > 0).sum())
        if n_produced < self.n_clusters:
            warnings_list.append(
                f"Only {n_produced} of {self.n_clusters} clusters are non-empty."
            )

        prototypes = np.empty((self.n_clusters, n_features), dtype=np.float64)
        prototypes[:, num_idx] = best.proto_num
        for col, j in enumerate(cat_idx):
            prototypes[:, j] = categories[col][best.proto_cat[:, col]]

        metadata: dict[str, Any] = {
            "parameters": self.get_params(),
            "backend": "own NumPy implementation (no clustering library)",
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "cluster_sizes": {k: int(s) for k, s in enumerate(sizes) if s},
            "warnings": warnings_list,
            "random_state_used": int(seed),
            "init_method": "random (K distinct objects, Huang 1997)",
            "numeric_features": num_idx,
            "categorical_features": cat_idx,
            "gamma_used": gamma,
            "gamma_rule": gamma_rule,
            "objective_name": "Huang cost: squared Euclidean (numeric) + gamma * mismatches (categorical)",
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
        }

        self.labels_ = best.labels.copy()
        self.cluster_prototypes_ = prototypes
        self.cost_ = float(best.cost)
        self.gamma_ = gamma
        self.n_iter_ = best.n_iter
        self._result = ClusterResult(
            algorithm=ALGORITHM_NAME,
            labels=best.labels.copy(),
            memberships=None,
            n_clusters=n_produced,
            n_noise=0,
            execution_time=float(elapsed),
            metadata=metadata,
        )
        return self

    def fit_predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        self.fit(X)
        if self.labels_ is None:
            raise RuntimeError("KPrototypes fit finished without producing labels.")
        return self.labels_.copy()

    def get_result(self) -> ClusterResult:
        """Return a copy of the last fit's ``ClusterResult``; ``RuntimeError`` before ``fit``."""
        if self._result is None:
            raise RuntimeError(
                "KPrototypesClusterer is not fitted; call fit() or fit_predict() first."
            )
        return copy.deepcopy(self._result)

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"KPrototypesClusterer({params})"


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
    """
    if isinstance(k_values, (str, bytes)) or not isinstance(k_values, Sequence):
        raise TypeError("k_values must be a sequence of ints.")
    if isinstance(seeds, (str, bytes)) or not isinstance(seeds, Sequence):
        raise TypeError("seeds must be a sequence of ints.")
    if len(k_values) == 0 or len(seeds) == 0:
        raise ValueError("k_values and seeds must be non-empty.")
    ks = [_check_int("n_clusters", k, 1) for k in k_values]
    seed_list = [_check_int("random_state", s, 0) for s in seeds]

    per_k: list[list[float]] = []
    gamma_used: float | None = None
    for k in ks:
        costs = []
        for seed in seed_list:
            model = KPrototypesClusterer(
                n_clusters=k,
                categorical_features=categorical_features,
                gamma=gamma,
                max_iter=max_iter,
                random_state=seed,
            ).fit(X)
            costs.append(float(model.cost_))
            gamma_used = model.gamma_
        per_k.append(costs)

    means = [float(np.mean(c)) for c in per_k]
    stds = [float(np.std(c)) for c in per_k]
    return {
        "k_values": ks,
        "seeds": seed_list,
        "gamma_used": gamma_used,
        "cost_mean": means,
        "cost_std": stds,
        "cost_per_seed": per_k,
    }
