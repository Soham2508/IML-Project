"""Aggregating result rows over seeds and choosing the best configuration (label-free)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from iml_project_v3.experiments.execution import config_params, successful_runs

__all__ = ["CRITERIA", "best_params", "select_best", "summarize"]

CRITERIA: dict[str, bool] = {  # metric -> higher is better
    "silhouette": True,
    "davies_bouldin": False,
    "calinski_harabasz": True,
}


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and population std (ddof=0) of every numeric column per configuration."""
    successful = successful_runs(runs)
    keys = ["dataset", "algorithm", "config_id"]
    param_cols = [c for c in successful.columns if c.startswith("param_")]
    numeric = [
        c for c in successful.columns
        if c not in keys + param_cols + ["seed", "error"]
        and pd.api.types.is_numeric_dtype(successful[c])
    ]
    grouped = successful.groupby(keys, sort=False, dropna=False)
    means = grouped[numeric].mean().add_suffix("_mean")
    stds = grouped[numeric].std(ddof=0).fillna(0.0).add_suffix("_std")
    params = grouped[param_cols].first()
    counts = grouped.size().rename("n_runs")
    return pd.concat([params, counts, means, stds], axis=1).reset_index()


def select_best(
    summary: pd.DataFrame,
    criterion: str = "silhouette",
    max_noise_fraction: float = 0.3,
    max_clusters: int = 15,
) -> pd.DataFrame:
    """Best configuration per (dataset, algorithm) by an internal criterion (labels never used).

    Only configurations with 2..max_clusters clusters and at most ``max_noise_fraction``
    noise are eligible: the silhouette of many tiny clusters (e.g. BIRCH with a small
    threshold and no global step) can be high without giving an interpretable partition.

    Exact ties (identical partitions, e.g. DBSCAN's search algorithms or gamma on data
    without categorical attributes) are broken by ``config_id``, so the choice is
    reproducible; execution time varies between runs and is not used.
    """
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {sorted(CRITERIA)}, got {criterion!r}.")
    column = f"{criterion}_mean"
    eligible = summary[
        (summary["n_clusters_mean"] >= 2)
        & (summary["n_clusters_mean"] <= max_clusters)
        & (summary["noise_fraction_mean"] <= max_noise_fraction)
        & summary[column].notna()
    ]
    ascending = not CRITERIA[criterion]
    best = (
        eligible.sort_values([column, "config_id"], ascending=[ascending, True])
        .groupby(["dataset", "algorithm"], sort=False)
        .head(1)
        .reset_index(drop=True)
    )
    best.insert(3, "selection_criterion", f"{criterion} ({'max' if CRITERIA[criterion] else 'min'})")
    return best


def best_params(best_row: pd.Series) -> dict[str, Any]:
    """Constructor parameters of a ``summarize``/``select_best`` row."""
    return config_params(best_row["config_id"])
