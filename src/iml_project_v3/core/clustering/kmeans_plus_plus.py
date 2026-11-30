"""K-Means++ (improved K-Means, assignment task 5) implemented from scratch in pure Python.

K-Means++ addresses issue (ii) of the assignment, the definition of the initial
centroids. Plain K-Means (random data points as seeds) can start with several centroids in
the same natural group and converge to a poor local optimum. K-Means++
spreads the seeds out (Arthur & Vassilvitskii, 2007):

1. Choose the first centroid uniformly at random among the data points.
2. For every point x, let D(x) be the distance to its closest centroid chosen
   so far.
3. Choose the next centroid among the data points with probability
   D(x)^2 / sum_x D(x)^2 ("D^2 sampling").
4. Repeat 2-3 until K centroids are chosen, then run standard K-Means.

With D^2 seeding the expected SSE is O(log K)-competitive with the optimal
clustering *before* any Lloyd iteration (Arthur & Vassilvitskii, Theorem 3.1).

Only the seeding differs from ``KMeansClusterer``: assignment, centroid
update, stopping rule, empty-cluster handling and restarts are the same code
(``kmeans._lloyd``), so a K-Means vs K-Means++ comparison isolates the effect
of the initialisation.

With ``metric="sqeuclidean"`` the sampling weight is the squared Euclidean
distance, i.e. exactly D^2. With ``metric="manhattan"`` (K-Medians) the weight
is the L1 distance itself, the D^l sampling with l = 1 that the paper's
Section 5 analyses for the l-th power objective, so the weight always matches
the objective being minimised.

Already chosen points (and their duplicates) have weight 0, so the K seeds
are always distinct rows. ``X`` therefore needs at least K distinct rows.

Usage::

    import sys
    sys.path.insert(0, "src")

    from iml_project_v3.core.clustering.kmeans_plus_plus import (
        KMeansPlusPlusClusterer,
        elbow_curve,
    )

    labels = KMeansPlusPlusClusterer(n_clusters=3, random_state=0).fit_predict(X)
    curve = elbow_curve(X, k_values=range(2, 11), seeds=range(10))

References
----------
Arthur, D., & Vassilvitskii, S. (2007). K-Means++: The advantages of careful
seeding. Proceedings of the Eighteenth Annual ACM-SIAM Symposium on Discrete
Algorithms, pp. 1027-1035.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from iml_project_v3.core.clustering.kmeans import (
    DistanceFn,
    KMeansClusterer,
    Point,
    objective_curve,
)

ALGORITHM_NAMES: dict[str, str] = {
    "sqeuclidean": "KMeans++",
    "manhattan": "KMeans++-manhattan",
}


def kmeanspp_seeder(
    points: list[Point],
    distinct_points: list[tuple[float, ...]],
    n_clusters: int,
    rng: random.Random,
    distance: DistanceFn,
) -> list[Point]:
    """Choose ``n_clusters`` initial centroids from ``points`` by D^2 sampling.

    ``distance`` is the metric's own cost (squared Euclidean or L1), so the
    weights are D(x)^2 for K-Means and D(x) for K-Medians. ``distinct_points``
    is part of the ``Seeder`` signature and is not needed here: duplicates of
    a chosen point get weight 0 automatically.
    """
    if len(distinct_points) < n_clusters:
        raise ValueError(
            f"n_clusters={n_clusters} but X has only {len(distinct_points)} "
            "distinct rows; K-Means++ needs K distinct points."
        )
    first = points[rng.randrange(len(points))]
    centroids: list[Point] = [list(first)]
    closest = [distance(point, first) for point in points]

    for _ in range(1, n_clusters):
        total = math.fsum(closest)
        threshold = rng.random() * total
        cumulative = 0.0
        chosen = -1
        for i, weight in enumerate(closest):
            if weight <= 0.0:
                continue
            cumulative += weight
            chosen = i
            if cumulative > threshold:
                break
        if chosen < 0:  # pragma: no cover - impossible with >= K distinct rows
            raise RuntimeError("All points coincide with the chosen centroids.")
        centroid = list(points[chosen])
        centroids.append(centroid)
        for i, point in enumerate(points):
            d = distance(point, centroid)
            closest[i] = min(closest[i], d)
    return centroids


class KMeansPlusPlusClusterer(KMeansClusterer):
    """K-Means with K-Means++ seeding; same interface and ``ClusterResult`` as ``KMeansClusterer``."""

    _seeder = staticmethod(kmeanspp_seeder)
    _algorithm_names = ALGORITHM_NAMES

    def __init__(
        self,
        n_clusters: int = 3,
        n_init: int = 1,
        max_iter: int = 300,
        metric: str = "sqeuclidean",
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n_clusters=n_clusters,
            init="random",
            n_init=n_init,
            max_iter=max_iter,
            metric=metric,
            random_state=random_state,
        )
        self.init = "k-means++"

    @property
    def _init_method_label(self) -> str:  # type: ignore[override]
        power = "D^2" if self.metric == "sqeuclidean" else "D^1"
        return f"k-means++ ({power} sampling, Arthur & Vassilvitskii 2007)"

    def get_params(self) -> dict[str, Any]:
        params = super().get_params()
        del params["init"]
        return params


def elbow_curve(
    X: npt.NDArray[np.float64],
    k_values: Sequence[int],
    seeds: Sequence[int],
    metric: str = "sqeuclidean",
    max_iter: int = 300,
) -> dict[str, Any]:
    """``kmeans.elbow_curve`` with K-Means++ seeding (same keys, no labels used)."""
    return objective_curve(X, k_values, seeds, metric, max_iter, seeder=kmeanspp_seeder)
