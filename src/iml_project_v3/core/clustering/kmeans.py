"""K-Means clustering implemented from scratch in pure Python (Lloyd's algorithm).

The algorithm follows the basic K-Means of the course (session 2, slide 7):

1. Select K points as initial centroids.
2. Repeat: assign every point to its closest centroid, then recompute the
   centroid of each cluster.
3. Until the centroids do not change.

No library implements or accelerates the clustering. All of the algorithm
(initialisation, distances, assignment, centroid update, stopping, empty
clusters, restarts) uses plain Python lists and loops plus the standard
library (``random``, ``math``, ``statistics``, ``time``). NumPy appears only at
the module boundary, because the team contract (``ClusterResult``) receives
``X`` as a NumPy array and returns labels as an ``int64`` NumPy array: ``X`` is
validated and converted to nested lists once (``X.tolist()``), and the final
labels and centroids are converted back. No NumPy operation is used inside the
algorithm. As a consequence, its run times are those of interpreted Python and
are not comparable with scikit-learn's compiled DBSCAN/BIRCH.

Distances and centroid updates
------------------------------
* ``metric="sqeuclidean"`` (default, required by the assignment): squared
  Euclidean distance with the **mean** as centroid. The objective is the SSE
  (inertia), ``sum_i ||x_i - c_{label(i)}||^2``. The mean is the exact
  minimiser of the SSE of a cluster: the gradient ``-2 * sum_i (x_i - c)``
  is zero at ``c = mean``. Both steps therefore never increase the SSE.
* ``metric="manhattan"`` (extension): L1 distance with the per-feature
  **median** as centroid (i.e. K-Medians). The mean is not appropriate for L1:
  ``sum_i |x_ij - c_j|`` is minimised by the median of each feature, not by
  the mean (the mean minimises squared deviations). With the median, both
  steps never increase the sum of L1 distances, so the algorithm still
  converges.

Algorithm details
-----------------
* Initialisation (``init="random"``): MacQueen's second method (Celebi et al.,
  2013), often attributed to Forgy: K *distinct* data rows chosen at
  random with ``random.Random(seed)``. Distinct rows prevent two identical
  starting centroids when the data contain duplicates (e.g. CMC). ``init`` can
  also be an explicit ``(n_clusters, n_features)`` array of starting
  centroids.
* Assignment: each point goes to the closest centroid; ties go to the lowest
  cluster index.
* Stopping: the run stops when no point changes cluster (then the recomputed
  centroids are identical, which is the slide's "centroids do not change"
  rule without a floating-point tolerance), or after ``max_iter`` iterations,
  in which case ``metadata["converged"]`` is False and a warning is recorded.
* Empty clusters: if a cluster loses all its points, its centroid is moved to
  the point farthest from its own centroid (taken from a cluster with more
  than one point). The event is logged in ``metadata["empty_cluster_events"]``
  and the run keeps K clusters. This also never increases the objective.
* Restarts: ``n_init`` runs with consecutive draws from the same seeded
  generator; the run with the lowest objective is kept. The default
  ``n_init=1`` gives one run per seed, so the runner can report the mean and
  variability over seeds, as the assignment asks.

Choosing K
----------
``elbow_curve(X, k_values, seeds)`` runs K-Means for every K and seed and
returns the mean and standard deviation of the objective per K, without using
any class labels. The objective always decreases as K grows, so look for the
elbow and combine it with internal indices such as the silhouette or the
Davies-Bouldin index (computed by the evaluator with ``sklearn.metrics``).

Usage (runnable from the project root)::

    import sys
    sys.path.insert(0, "src")

    import numpy as np
    from iml_project_v3.core.clustering.kmeans import KMeansClusterer, elbow_curve

    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 0.3, size=(100, 2)) for c in (0.0, 5.0, 10.0)])
    curve = elbow_curve(X, k_values=[1, 2, 3, 4, 5], seeds=[0, 1, 2])
    kmeans = KMeansClusterer(n_clusters=3, random_state=0)
    labels = kmeans.fit_predict(X)  # only X; true labels are never passed
    result = kmeans.get_result()  # ClusterResult
    print(result.n_clusters, result.metadata["inertia"], result.execution_time)

References
----------
Lloyd, S. P. (1982). Least squares quantization in PCM. IEEE Transactions on
Information Theory, 28(2), 129-137.

MacQueen, J. (1967). Some methods for classification and analysis of
multivariate observations. In Proceedings of the Fifth Berkeley Symposium on
Mathematical Statistics and Probability, Vol. 1, pp. 281-297.

Celebi, M. E., Kingravi, H. A., & Vela, P. A. (2013). A comparative study of
efficient initialization methods for the k-means clustering algorithm. Expert
Systems with Applications, 40(1), 200-210. (Forgy's method proper assigns points
to random clusters; random data points as centres is MacQueen's second method.)

Forgy, E. W. (1965). Cluster analysis of multivariate data: efficiency versus
interpretability of classifications. Biometrics, 21, 768-769.

Jain, A. K. (2010). Data clustering: 50 years beyond K-means. Pattern
Recognition Letters, 31(8), 651-666.

Bradley, P. S., Mangasarian, O. L., & Street, W. N. (1997). Clustering via
concave minimization. Advances in Neural Information Processing Systems 9,
pp. 368-374. (K-Median with the L1 norm and the median update.)
"""

from __future__ import annotations

import copy
import math
import random
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from iml_project_v3.core.clustering.base import BaseClusterer, summarize_labels
from iml_project_v3.utils.contracts import ClusterResult
from iml_project_v3.utils.statistics import summarize_per_seed
from iml_project_v3.utils.validation import (
    as_feature_matrix,
    check_choice,
    check_initial_centers,
    check_int,
    check_int_sequence,
    check_random_state,
    resolve_seed,
)

Point = list[float]

VALID_METRICS: tuple[str, ...] = ("sqeuclidean", "manhattan")
VALID_INITS: tuple[str, ...] = ("random",)

# Name of the objective and of the centroid update for each metric.
OBJECTIVE_NAMES: dict[str, str] = {
    "sqeuclidean": "SSE (sum of squared Euclidean distances)",
    "manhattan": "sum of Manhattan (L1) distances",
}
CENTROID_UPDATES: dict[str, str] = {"sqeuclidean": "mean", "manhattan": "median"}
ALGORITHM_NAMES: dict[str, str] = {
    "sqeuclidean": "KMeans",
    "manhattan": "KMeans-manhattan",
}


# ---------------------------------------------------------------------------
# Pure-Python building blocks of the algorithm
# ---------------------------------------------------------------------------


def squared_euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    """Squared Euclidean distance ``sum_j (a_j - b_j)^2``."""
    total = 0.0
    for a_j, b_j in zip(a, b):
        diff = a_j - b_j
        total += diff * diff
    return total


def manhattan(a: Sequence[float], b: Sequence[float]) -> float:
    """Manhattan (L1) distance ``sum_j |a_j - b_j|``."""
    total = 0.0
    for a_j, b_j in zip(a, b):
        total += abs(a_j - b_j)
    return total


def mean_centroid(points: list[Point]) -> Point:
    """Per-feature mean: the minimiser of the SSE of a cluster."""
    n = len(points)
    return [math.fsum(column) / n for column in zip(*points)]


def median_centroid(points: list[Point]) -> Point:
    """Per-feature median: the minimiser of the sum of L1 distances of a cluster."""
    return [float(statistics.median(column)) for column in zip(*points)]


DISTANCES: dict[str, Callable[[Sequence[float], Sequence[float]], float]] = {
    "sqeuclidean": squared_euclidean,
    "manhattan": manhattan,
}
CENTROID_FUNCTIONS: dict[str, Callable[[list[Point]], Point]] = {
    "sqeuclidean": mean_centroid,
    "manhattan": median_centroid,
}


DistanceFn = Callable[[Sequence[float], Sequence[float]], float]
# (points, distinct_points, n_clusters, rng, distance) -> initial centroids
Seeder = Callable[
    [list[Point], list[tuple[float, ...]], int, random.Random, DistanceFn], list[Point]
]


def random_points_seeder(
    points: list[Point],
    distinct_points: list[tuple[float, ...]],
    n_clusters: int,
    rng: random.Random,
    distance: DistanceFn,
) -> list[Point]:
    """``Seeder``: K distinct data rows drawn without replacement (MacQueen's second method)."""
    return [list(point) for point in rng.sample(distinct_points, n_clusters)]


def _distinct_points(points: list[Point], n_clusters: int) -> list[tuple[float, ...]]:
    """Distinct rows of ``points`` (first-seen order); at least ``n_clusters`` are required."""
    distinct = list(dict.fromkeys(tuple(point) for point in points))
    if len(distinct) < n_clusters:
        raise ValueError(
            f"n_clusters={n_clusters} but X has only {len(distinct)} "
            "distinct rows; random initialisation needs K distinct points."
        )
    return distinct


def _assign_sqeuclidean(
    points: list[Point],
    centroids: list[Point],
    prev_labels: list[int] | None,
) -> tuple[list[int], list[float]]:
    """Inlined squared-Euclidean assignment with early-exit partial-sum pruning."""
    if len(centroids) == 1:
        c0 = centroids[0]
        distances: list[float] = []
        append_d = distances.append
        for point in points:
            total = 0.0
            for a_j, b_j in zip(point, c0):
                diff = a_j - b_j
                total += diff * diff
            append_d(total)
        return [0] * len(points), distances

    labels: list[int] = []
    distances = []
    append_l = labels.append
    append_d = distances.append
    indexed = list(enumerate(centroids))

    if prev_labels is None:
        c0 = centroids[0]
        rest = indexed[1:]
        for point in points:
            best_k = 0
            best_d = 0.0
            for a_j, b_j in zip(point, c0):
                diff = a_j - b_j
                best_d += diff * diff
            for k, centroid in rest:
                total = 0.0
                for a_j, b_j in zip(point, centroid):
                    diff = a_j - b_j
                    total += diff * diff
                    if total >= best_d:
                        break
                else:
                    if total < best_d:
                        best_k = k
                        best_d = total
            append_l(best_k)
            append_d(best_d)
        return labels, distances

    for point, best_k in zip(points, prev_labels):
        c_prev = centroids[best_k]
        best_d = 0.0
        for a_j, b_j in zip(point, c_prev):
            diff = a_j - b_j
            best_d += diff * diff
        for k, centroid in indexed:
            if k == best_k:
                continue
            total = 0.0
            if k < best_k:
                for a_j, b_j in zip(point, centroid):
                    diff = a_j - b_j
                    total += diff * diff
                    if total > best_d:
                        break
                else:
                    if total <= best_d:
                        best_k = k
                        best_d = total
            else:
                for a_j, b_j in zip(point, centroid):
                    diff = a_j - b_j
                    total += diff * diff
                    if total >= best_d:
                        break
                else:
                    if total < best_d:
                        best_k = k
                        best_d = total
        append_l(best_k)
        append_d(best_d)
    return labels, distances


def _assign_manhattan(
    points: list[Point],
    centroids: list[Point],
    prev_labels: list[int] | None,
) -> tuple[list[int], list[float]]:
    """Inlined Manhattan assignment with early-exit partial-sum pruning."""
    if len(centroids) == 1:
        c0 = centroids[0]
        distances: list[float] = []
        append_d = distances.append
        for point in points:
            total = 0.0
            for a_j, b_j in zip(point, c0):
                total += abs(a_j - b_j)
            append_d(total)
        return [0] * len(points), distances

    labels: list[int] = []
    distances = []
    append_l = labels.append
    append_d = distances.append
    indexed = list(enumerate(centroids))

    if prev_labels is None:
        c0 = centroids[0]
        rest = indexed[1:]
        for point in points:
            best_k = 0
            best_d = 0.0
            for a_j, b_j in zip(point, c0):
                best_d += abs(a_j - b_j)
            for k, centroid in rest:
                total = 0.0
                for a_j, b_j in zip(point, centroid):
                    total += abs(a_j - b_j)
                    if total >= best_d:
                        break
                else:
                    if total < best_d:
                        best_k = k
                        best_d = total
            append_l(best_k)
            append_d(best_d)
        return labels, distances

    for point, best_k in zip(points, prev_labels):
        c_prev = centroids[best_k]
        best_d = 0.0
        for a_j, b_j in zip(point, c_prev):
            best_d += abs(a_j - b_j)
        for k, centroid in indexed:
            if k == best_k:
                continue
            total = 0.0
            if k < best_k:
                for a_j, b_j in zip(point, centroid):
                    total += abs(a_j - b_j)
                    if total > best_d:
                        break
                else:
                    if total <= best_d:
                        best_k = k
                        best_d = total
            else:
                for a_j, b_j in zip(point, centroid):
                    total += abs(a_j - b_j)
                    if total >= best_d:
                        break
                else:
                    if total < best_d:
                        best_k = k
                        best_d = total
        append_l(best_k)
        append_d(best_d)
    return labels, distances


def _assign(
    points: list[Point],
    centroids: list[Point],
    distance: Callable[[Sequence[float], Sequence[float]], float],
    prev_labels: list[int] | None = None,
) -> tuple[list[int], list[float]]:
    """Assign each point to its closest centroid (ties: lowest index).

    Returns the labels and each point's distance to its assigned centroid.
    """
    if distance is squared_euclidean:
        return _assign_sqeuclidean(points, centroids, prev_labels)
    if distance is manhattan:
        return _assign_manhattan(points, centroids, prev_labels)

    labels: list[int] = []
    distances: list[float] = []
    for point in points:
        best_k = 0
        best_d = distance(point, centroids[0])
        for k in range(1, len(centroids)):
            d = distance(point, centroids[k])
            if d < best_d:
                best_k, best_d = k, d
        labels.append(best_k)
        distances.append(best_d)
    return labels, distances


def _update_centroids(
    points: list[Point],
    labels: list[int],
    distances: list[float],
    n_clusters: int,
    centroid_of: Callable[[list[Point]], Point],
    iteration: int,
    events: list[dict[str, Any]],
) -> list[Point]:
    """Recompute every centroid from its members and refill empty clusters.

    An empty cluster takes the point farthest from its current centroid,
    among clusters that keep at least one other point. Each point is used at
    most once, so several empty clusters get different points.
    """
    member_points: list[list[Point]] = [[] for _ in range(n_clusters)]
    for point, label in zip(points, labels):
        member_points[label].append(point)

    new_centroids: list[Point | None] = [
        centroid_of(cluster_pts) if cluster_pts else None
        for cluster_pts in member_points
    ]

    empty_clusters = [k for k in range(n_clusters) if not member_points[k]]
    if empty_clusters:
        sizes = [len(cluster_pts) for cluster_pts in member_points]
        # Farthest first; sorted() is stable, so ties keep the lowest index first.
        candidates = iter(sorted(range(len(points)), key=lambda i: -distances[i]))
        for k in empty_clusters:
            for i in candidates:
                if sizes[labels[i]] > 1:
                    break
            else:  # pragma: no cover - impossible when n_samples >= n_clusters
                raise RuntimeError("No point available to refill an empty cluster.")
            sizes[labels[i]] -= 1
            new_centroids[k] = list(points[i])
            events.append(
                {
                    "iteration": iteration,
                    "cluster": k,
                    "point_index": i,
                    "distance": distances[i],
                }
            )
    return [centroid for centroid in new_centroids if centroid is not None]


@dataclass
class _Run:
    """Outcome of one Lloyd run (internal)."""

    labels: list[int]
    centroids: list[Point]
    objective: float
    objective_history: list[float]
    n_iter: int
    converged: bool
    empty_cluster_events: list[dict[str, Any]]


def _lloyd(
    points: list[Point],
    initial_centroids: list[Point],
    distance: Callable[[Sequence[float], Sequence[float]], float],
    centroid_of: Callable[[list[Point]], Point],
    max_iter: int,
) -> _Run:
    """Run Lloyd's algorithm from ``initial_centroids`` until labels stop changing.

    ``objective_history[0]`` is the objective of the first assignment to the
    initial centroids; entry ``t`` is the objective after iteration ``t``
    (update + reassignment). It never increases.
    """
    n_clusters = len(initial_centroids)
    centroids = [list(c) for c in initial_centroids]
    labels, distances = _assign(points, centroids, distance)
    history = [math.fsum(distances)]
    events: list[dict[str, Any]] = []
    converged = False
    n_iter = 0

    for iteration in range(1, max_iter + 1):
        centroids = _update_centroids(
            points, labels, distances, n_clusters, centroid_of, iteration, events
        )
        new_labels, distances = _assign(points, centroids, distance, prev_labels=labels)
        history.append(math.fsum(distances))
        n_iter = iteration
        if new_labels == labels:  # nothing moved: centroids would not change
            converged = True
            break
        labels = new_labels

    return _Run(
        labels=labels,
        centroids=centroids,
        objective=history[-1],
        objective_history=history,
        n_iter=n_iter,
        converged=converged,
        empty_cluster_events=events,
    )


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------


class KMeansClusterer(BaseClusterer):
    """K-Means (Lloyd's algorithm) in pure Python, producing a ``ClusterResult``."""

    _fitted_attributes = ("labels_", "cluster_centers_", "inertia_", "n_iter_")

    # Overridden by K-Means++, which differs only in how the centroids are seeded.
    _seeder = staticmethod(random_points_seeder)
    _init_method_label: str = "random data points (MacQueen's second method, distinct rows)"
    _algorithm_names: dict[str, str] = ALGORITHM_NAMES

    def __init__(
        self,
        n_clusters: int = 3,
        init: str | npt.ArrayLike = "random",
        n_init: int = 1,
        max_iter: int = 300,
        metric: str = "sqeuclidean",
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = check_int("n_clusters", n_clusters, min_value=1)
        explicit = check_initial_centers(init, self.n_clusters, VALID_INITS)
        self.init: str | list[Point] = explicit if isinstance(explicit, str) else explicit.tolist()
        self.n_init = check_int("n_init", n_init, min_value=1)
        self.max_iter = check_int("max_iter", max_iter, min_value=1)
        self.metric = check_choice("metric", metric, VALID_METRICS)
        self.random_state = check_random_state(random_state)
        self._reset_fit_state()

    def get_params(self) -> dict[str, Any]:
        """Return the constructor parameters as a plain dict."""
        return {
            "n_clusters": self.n_clusters,
            "init": copy.deepcopy(self.init),
            "n_init": self.n_init,
            "max_iter": self.max_iter,
            "metric": self.metric,
            "random_state": self.random_state,
        }

    def fit(self, X: npt.NDArray[np.float64]) -> KMeansClusterer:
        """Cluster ``X`` (finite numeric, shape ``(n_samples, n_features)``).

        The timing covers the whole pure-Python algorithm (conversion of ``X``
        to lists, initialisation and all ``n_init`` runs); input validation and
        the packaging of the result are excluded.
        """
        self._reset_fit_state()
        X_valid = as_feature_matrix(X)
        n_samples, n_features = X_valid.shape

        if self.n_clusters > n_samples:
            raise ValueError(
                f"n_clusters={self.n_clusters} is larger than n_samples={n_samples}."
            )
        explicit_init = not isinstance(self.init, str)
        if explicit_init and len(self.init[0]) != n_features:
            raise ValueError(
                f"init has {len(self.init[0])} features but X has {n_features}."
            )

        # The seed actually used is recorded, so a random_state=None run can be repeated.
        seed = resolve_seed(self.random_state)
        warnings_list: list[str] = []
        n_runs = self.n_init
        if explicit_init and self.n_init > 1:
            n_runs = 1
            warnings_list.append(
                f"n_init={self.n_init} ignored: explicit init centroids give "
                "identical runs, so a single run was made."
            )

        distance = DISTANCES[self.metric]
        centroid_of = CENTROID_FUNCTIONS[self.metric]

        start = time.perf_counter()
        points: list[Point] = X_valid.tolist()  # NumPy -> plain Python, once
        rng = random.Random(seed)
        distinct = [] if explicit_init else _distinct_points(points, self.n_clusters)
        runs: list[_Run] = []
        for _ in range(n_runs):
            initial = self.init if explicit_init else self._seeder(
                points, distinct, self.n_clusters, rng, distance
            )
            runs.append(_lloyd(points, initial, distance, centroid_of, self.max_iter))
        best_index = min(range(n_runs), key=lambda r: runs[r].objective)
        best = runs[best_index]
        elapsed = time.perf_counter() - start

        if not best.converged:
            warnings_list.append(
                f"Did not converge within max_iter={self.max_iter} iterations; "
                "labels and centroids are those of the last iteration."
            )
        labels = np.asarray(best.labels, dtype=np.int64)
        summary = summarize_labels(labels)
        if summary.n_clusters < self.n_clusters:
            warnings_list.append(
                f"Only {summary.n_clusters} of {self.n_clusters} clusters are non-empty."
            )
        centers = np.asarray(best.centroids, dtype=np.float64)

        metadata: dict[str, Any] = {
            "parameters": self.get_params(),
            "backend": "own pure-Python implementation (no library in the algorithm)",
            "n_samples": int(n_samples),
            "n_features": int(n_features),
            "cluster_sizes": summary.cluster_sizes,
            "warnings": warnings_list,
            "random_state_used": seed,
            "init_method": "explicit" if explicit_init else self._init_method_label,
            "metric": self.metric,
            "centroid_update": CENTROID_UPDATES[self.metric],
            "objective_name": OBJECTIVE_NAMES[self.metric],
            "inertia": best.objective,
            "objective_history": list(best.objective_history),
            "n_iter": best.n_iter,
            "converged": best.converged,
            "empty_cluster_events": copy.deepcopy(best.empty_cluster_events),
            "n_runs": n_runs,
            "best_run_index": best_index,
            "run_objectives": [run.objective for run in runs],
            "cluster_centers": [list(c) for c in best.centroids],
        }

        self.labels_ = labels
        self.cluster_centers_ = centers
        self.inertia_ = float(best.objective)
        self.n_iter_ = best.n_iter
        self._result = ClusterResult(
            algorithm=self._algorithm_names[self.metric],
            labels=labels.copy(),
            memberships=None,
            n_clusters=summary.n_clusters,
            n_noise=0,
            execution_time=float(elapsed),
            metadata=metadata,
        )
        return self

# ---------------------------------------------------------------------------
# Label-free helper for choosing K
# ---------------------------------------------------------------------------


def elbow_curve(
    X: npt.NDArray[np.float64],
    k_values: Sequence[int],
    seeds: Sequence[int],
    metric: str = "sqeuclidean",
    max_iter: int = 300,
) -> dict[str, Any]:
    """Run K-Means for every K and seed; return the objective per K (no labels used).

    Returns a dict of plain lists, aligned with ``k_values``:

    * ``"k_values"``: the K values, in the given order.
    * ``"objective_mean"`` / ``"objective_std"``: mean and population standard
      deviation (ddof=0, as in the team's aggregation) over the seeds.
    * ``"objective_per_seed"``: one list per K with one objective per seed.
    * ``"seeds"``, ``"metric"``, ``"objective_name"``.

    The objective always decreases as K grows; look for the elbow (where the
    decrease levels off) rather than the minimum.
    """
    return objective_curve(X, k_values, seeds, metric, max_iter, seeder=random_points_seeder)


def objective_curve(
    X: npt.NDArray[np.float64],
    k_values: Sequence[int],
    seeds: Sequence[int],
    metric: str,
    max_iter: int,
    seeder: Seeder,
) -> dict[str, Any]:
    """``elbow_curve`` with a pluggable seeding (shared with K-Means++)."""
    k_list = check_int_sequence("k_values", k_values, min_value=1)
    seed_list = check_int_sequence("seeds", seeds, min_value=0)
    max_iter = check_int("max_iter", max_iter, min_value=1)
    metric = check_choice("metric", metric, VALID_METRICS)

    X_valid = as_feature_matrix(X)
    n_samples = X_valid.shape[0]
    largest_k = max(k_list)
    if largest_k > n_samples:
        raise ValueError(f"n_clusters={largest_k} is larger than n_samples={n_samples}.")
    points: list[Point] = X_valid.tolist()
    distinct = _distinct_points(points, largest_k)

    distance = DISTANCES[metric]
    centroid_of = CENTROID_FUNCTIONS[metric]

    per_k: list[list[float]] = []
    for k in k_list:
        objectives = []
        for seed in seed_list:
            initial = seeder(points, distinct, k, random.Random(seed), distance)
            run = _lloyd(points, initial, distance, centroid_of, max_iter)
            objectives.append(float(run.objective))
        per_k.append(objectives)

    return {
        "k_values": k_list,
        "seeds": seed_list,
        "metric": metric,
        "objective_name": OBJECTIVE_NAMES[metric],
        **summarize_per_seed("objective", per_k),
    }
