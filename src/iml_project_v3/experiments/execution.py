"""Running clustering configurations: one fit, evaluated, turned into a result row."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from iml_project_v3.core.clustering.registry import (
    DISPLAY_NAMES,
    SEEDED_ALGORITHMS,
    build_clusterer,
    get_spec,
)
from iml_project_v3.experiments.evaluation import ClusteringEvaluator
from iml_project_v3.utils.contracts import ClusterResult, EvaluationResult
from iml_project_v3.utils.preprocessing import PreparedDataset

__all__ = [
    "DEFAULT_SEEDS",
    "config_id",
    "config_params",
    "fit_configuration",
    "fit_matrix",
    "normalize_error_column",
    "prepare_algorithm_params",
    "resolve_algorithm_seeds",
    "run_algorithm",
    "run_single",
    "successful_runs",
]

DEFAULT_SEEDS: tuple[int, ...] = tuple(range(10))


def resolve_algorithm_seeds(algorithm: str, seeds: Sequence[int]) -> list[int | None]:
    """The seeds to run ``algorithm`` with: ``seeds`` if it is seeded, else one unseeded run."""
    return list(seeds) if algorithm in SEEDED_ALGORITHMS else [None]


def prepare_algorithm_params(
    algorithm: str, dataset: PreparedDataset, params: dict[str, Any]
) -> dict[str, Any]:
    """A copy of ``params`` completed for ``dataset`` (the categorical columns of mixed-data algorithms)."""
    prepared = dict(params)
    if get_spec(algorithm).uses_mixed_data:
        prepared.setdefault("categorical_features", list(dataset.categorical_indices))
    return prepared


def normalize_error_column(runs: pd.DataFrame) -> pd.DataFrame:
    """``runs`` with an ``error`` column of strings (``""`` for successful runs)."""
    runs = runs.copy()
    runs["error"] = runs["error"].fillna("").astype(str) if "error" in runs else ""
    return runs


def successful_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``runs`` without an error (all rows when there is no ``error`` column)."""
    if "error" not in runs:
        return runs
    return runs[runs["error"].fillna("") == ""]


def fit_matrix(algorithm: str, dataset: PreparedDataset) -> npt.NDArray[np.float64]:
    """The view of ``dataset`` that ``algorithm`` clusters (mixed for K-Prototypes, numeric otherwise)."""
    return dataset.X_mixed if get_spec(algorithm).uses_mixed_data else dataset.X


def config_id(params: dict[str, Any]) -> str:
    """Stable identifier of a configuration (its parameters except the seed)."""
    return json.dumps({k: v for k, v in params.items() if k != "random_state"}, sort_keys=True)


def config_params(config_id_value: str) -> dict[str, Any]:
    """Inverse of ``config_id``."""
    return json.loads(config_id_value)


def fit_configuration(
    dataset: PreparedDataset, algorithm: str, params: dict[str, Any]
) -> ClusterResult:
    """Fit ``algorithm`` with ``params`` on the right view of ``dataset``."""
    return build_clusterer(algorithm, params).fit(fit_matrix(algorithm, dataset)).get_result()


def run_single(
    dataset: PreparedDataset,
    algorithm: str,
    params: dict[str, Any],
    evaluator: ClusteringEvaluator | None = None,
) -> tuple[dict[str, Any], ClusterResult, EvaluationResult]:
    """Fit one configuration and evaluate it; returns ``(row, cluster_result, evaluation)``."""
    evaluator = evaluator or ClusteringEvaluator()
    result = fit_configuration(dataset, algorithm, params)
    evaluation = evaluator.evaluate(dataset.X, result.labels, dataset.y)
    row: dict[str, Any] = {
        "dataset": dataset.name,
        "algorithm": algorithm,
        "config_id": config_id(params),
        "seed": params.get("random_state"),
        **{
            f"param_{k}": json.dumps(v) if isinstance(v, (list, tuple)) else v
            for k, v in params.items()
            if k != "random_state"
        },
        "execution_time": result.execution_time,
        "n_clusters": result.n_clusters,
        "n_noise": result.n_noise,
        "noise_fraction": result.n_noise / dataset.n_samples,
        **{k: v for k, v in evaluation.metrics.items() if k not in ("n_clusters", "n_noise", "n_samples")},
    }
    for key in get_spec(algorithm).reported_metadata:
        value = result.metadata.get(key)
        row[key] = float(value) if isinstance(value, (bool, np.bool_)) else value
    return row, result, evaluation


def run_algorithm(
    dataset: PreparedDataset,
    algorithm: str,
    grid: Sequence[dict[str, Any]],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    evaluator: ClusteringEvaluator | None = None,
    log: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run every configuration of ``grid`` (and every seed for seeded algorithms)."""
    evaluator = evaluator or ClusteringEvaluator()
    run_seeds = resolve_algorithm_seeds(algorithm, seeds)
    rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    for config in grid:
        for seed in run_seeds:
            params = dict(config) if seed is None else {**config, "random_state": seed}
            try:
                row, _, _ = run_single(dataset, algorithm, params, evaluator)
                row["error"] = ""
            except (ValueError, RuntimeError) as exc:
                row = {
                    "dataset": dataset.name,
                    "algorithm": algorithm,
                    "config_id": config_id(params),
                    "seed": seed,
                    "error": str(exc),
                }
            rows.append(row)
    if log:
        n_failed = sum(1 for r in rows if r["error"])
        log(
            f"  {DISPLAY_NAMES[algorithm]:<14s} {len(grid):4d} configs x {len(run_seeds):2d} seeds "
            f"= {len(rows):5d} runs in {time.perf_counter() - start:6.1f} s"
            + (f" ({n_failed} skipped: invalid for this data)" if n_failed else "")
        )
    return rows
