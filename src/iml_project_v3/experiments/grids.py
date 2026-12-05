"""Parameter grids of every clustering algorithm: the place to change hyperparameters.

Each grid is a list of parameter dicts passed to the algorithm's constructor.
Seeded algorithms additionally get ``random_state`` from the runner, once per
seed. ``quick=True`` gives small grids for smoke tests.

DBSCAN's ``eps`` depends on the scale and dimension of the data, so it is not
fixed: for every (metric, min_samples) the candidates are quantiles of the
sorted k-distance curve with k = min_samples (Ester et al., 1996), computed
without class labels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from iml_project_v3.core.clustering.dbscan import (
    compatible_algorithms,
    k_distance_curve,
)
from iml_project_v3.core.clustering.registry import ALGORITHMS
from iml_project_v3.experiments.execution import prepare_algorithm_params
from iml_project_v3.utils.preprocessing import PreparedDataset

__all__ = [
    "BIRCH_BRANCHING_FACTORS",
    "BIRCH_N_CLUSTERS",
    "BIRCH_THRESHOLDS",
    "DBSCAN_EPS_QUANTILES",
    "DBSCAN_METRICS",
    "DBSCAN_MIN_SAMPLES",
    "DBSCAN_SEARCH_ALGORITHMS",
    "FCM_INITS",
    "FCM_MAX_ITER",
    "FCM_M_VALUES",
    "FCM_STOP_CRITERIA",
    "FCM_STOP_CRITERION",
    "FCM_TOL",
    "FCM_TOLS",
    "KMEANS_METRICS",
    "KPROTOTYPES_GAMMAS",
    "K_RANGE",
    "dbscan_eps_candidates",
    "default_grid",
]

K_RANGE: tuple[int, ...] = tuple(range(2, 11))

DBSCAN_METRICS: tuple[str, ...] = ("euclidean", "manhattan", "cosine")
DBSCAN_MIN_SAMPLES: tuple[int, ...] = (3, 5, 10, 20)
DBSCAN_EPS_QUANTILES: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
DBSCAN_SEARCH_ALGORITHMS: tuple[str, ...] = ("auto", "ball_tree", "kd_tree", "brute")

BIRCH_THRESHOLDS: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5)
BIRCH_BRANCHING_FACTORS: tuple[int, ...] = (10, 25, 50)
BIRCH_N_CLUSTERS: tuple[int | None, ...] = (None, 2, 3, 4, 5, 6, 8)

KMEANS_METRICS: tuple[str, ...] = ("sqeuclidean", "manhattan")
KPROTOTYPES_GAMMAS: tuple[float | None, ...] = (None, 0.1, 0.5, 1.0)
FCM_M_VALUES: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)
FCM_INITS: tuple[str, ...] = ("random_memberships", "random_centers")
FCM_MAX_ITER: int = 1000
FCM_STOP_CRITERION: str = "centers"
FCM_TOL: float = 1e-5
# Stopping-rule study (m=2, random_memberships): every criterion with every tolerance.
FCM_STOP_CRITERIA: tuple[str, ...] = ("centers", "memberships", "objective")
FCM_TOLS: tuple[float, ...] = (1e-3, 1e-5, 1e-7)


def dbscan_eps_candidates(
    X: npt.NDArray[np.float64], min_samples: int, metric: str, quantiles: tuple[float, ...]
) -> list[float]:
    """Positive, de-duplicated quantiles of the k-distance curve (k = ``min_samples``)."""
    distances = k_distance_curve(X, min(min_samples, X.shape[0]), metric=metric)
    candidates = sorted({round(float(v), 6) for v in np.quantile(distances, quantiles)})
    return [eps for eps in candidates if eps > 0]


def default_grid(algorithm: str, dataset: PreparedDataset, quick: bool = False) -> list[dict[str, Any]]:
    """Return the parameter grid of ``algorithm`` for ``dataset``."""
    k_values = (2, 3, 4) if quick else K_RANGE
    if algorithm == "dbscan":
        metrics = ("euclidean", "cosine") if quick else DBSCAN_METRICS
        min_samples_values = (5,) if quick else DBSCAN_MIN_SAMPLES
        quantiles = (0.5, 0.9) if quick else DBSCAN_EPS_QUANTILES
        grid = []
        for metric in metrics:
            searches = [a for a in DBSCAN_SEARCH_ALGORITHMS if a in compatible_algorithms(metric)]
            if quick:
                searches = searches[:1]
            for min_samples in min_samples_values:
                for eps in dbscan_eps_candidates(dataset.X, min_samples, metric, quantiles):
                    grid.extend(
                        {"eps": eps, "min_samples": min_samples, "metric": metric, "algorithm": a}
                        for a in searches
                    )
        return grid
    if algorithm == "birch":
        thresholds = (0.1, 0.3) if quick else BIRCH_THRESHOLDS
        factors = (50,) if quick else BIRCH_BRANCHING_FACTORS
        n_clusters = (None, 3) if quick else BIRCH_N_CLUSTERS
        return [
            {"threshold": t, "branching_factor": b, "n_clusters": k}
            for t in thresholds
            for b in factors
            for k in n_clusters
        ]
    if algorithm in ("kmeans", "kmeans++"):
        metrics = ("sqeuclidean",) if quick else KMEANS_METRICS
        return [{"n_clusters": k, "metric": metric} for metric in metrics for k in k_values]
    if algorithm == "kprototypes":
        gammas = (None,) if quick else KPROTOTYPES_GAMMAS
        return [
            {**prepare_algorithm_params(algorithm, dataset, {"n_clusters": k}), "gamma": g}
            for g in gammas
            for k in k_values
        ]
    if algorithm == "fcm":
        m_values = (2.0,) if quick else FCM_M_VALUES
        inits = FCM_INITS[:1] if quick else FCM_INITS
        grid = [
            {
                "n_clusters": c,
                "m": m,
                "init": init,
                "stop_criterion": FCM_STOP_CRITERION,
                "tol": FCM_TOL,
                "max_iter": FCM_MAX_ITER,
            }
            for init in inits
            for m in m_values
            for c in k_values
        ]
        if not quick:
            grid += [
                {
                    "n_clusters": c,
                    "m": 2.0,
                    "init": "random_memberships",
                    "stop_criterion": stop,
                    "tol": tol,
                    "max_iter": FCM_MAX_ITER,
                }
                for stop in FCM_STOP_CRITERIA
                for tol in FCM_TOLS
                for c in k_values
                if (stop, tol) != (FCM_STOP_CRITERION, FCM_TOL)
            ]
        return grid
    raise ValueError(f"Unknown algorithm {algorithm!r}; choose from {ALGORITHMS}.")
