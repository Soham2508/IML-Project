"""Derived analyses of a grid run: parameter influence, DBSCAN search algorithms,
FCM stopping rules, agreement between selection criteria and execution time
versus the number of observations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from iml_project_v3.experiments.aggregation import CRITERIA, best_params, select_best
from iml_project_v3.experiments.execution import (
    fit_configuration,
    resolve_algorithm_seeds,
    successful_runs,
)
from iml_project_v3.utils.preprocessing import PreparedDataset

__all__ = ["analysis_tables", "criterion_comparison", "run_scalability"]

_FCM_STUDY_COLUMNS = ("param_m", "param_init", "param_stop_criterion", "param_tol")
_SELECTION_COLUMNS = ("n_clusters_mean", "noise_fraction_mean")


def _dbscan_search_algorithm_effect(dbscan_runs: pd.DataFrame) -> pd.DataFrame:
    """Run time per (metric, search algorithm) and whether the algorithms give the same partitions."""
    timing = (
        dbscan_runs.groupby(["param_metric", "param_algorithm"])["execution_time"]
        .agg(
            execution_time_mean="mean",
            execution_time_std=lambda s: s.std(ddof=0),
            n_configs="count",
        )
        .reset_index()
    )
    partition_signature = (
        dbscan_runs[["n_clusters", "n_noise"]].astype(str).agg("/".join, axis=1)
        + "/" + dbscan_runs["ari"].round(10).astype(str)
    )
    is_identical_partition = (
        dbscan_runs.assign(partition_signature=partition_signature)
        .groupby(["param_metric", "param_eps", "param_min_samples"])["partition_signature"]
        .nunique() == 1
    )
    timing["identical_partitions_across_algorithms"] = timing["param_metric"].map(
        is_identical_partition.groupby(level=0).mean()
    )
    return timing


def _parameter_influence(summary: pd.DataFrame) -> pd.DataFrame | None:
    """Spread of silhouette, ARI and time over the values of each parameter of each algorithm."""
    rows = []
    for algorithm, group in summary.groupby("algorithm", sort=False):
        params = [c for c in group.columns if c.startswith("param_")
                  and group[c].notna().any() and c != "param_categorical_features"]
        for col in params:
            values = group[col].astype(str)
            if values.nunique() < 2:
                continue
            by_value = group.groupby(values)[["silhouette_mean", "ari_mean", "execution_time_mean"]].mean()
            silhouettes = by_value["silhouette_mean"].dropna()
            rows.append({
                "algorithm": algorithm,
                "parameter": col.removeprefix("param_"),
                "n_values": int(values.nunique()),
                "silhouette_spread": float(by_value["silhouette_mean"].max() - by_value["silhouette_mean"].min()),
                "ari_spread": float(by_value["ari_mean"].max() - by_value["ari_mean"].min()),
                "time_spread": float(by_value["execution_time_mean"].max()
                                     - by_value["execution_time_mean"].min()),
                "best_value_by_silhouette": silhouettes.idxmax() if not silhouettes.empty else None,
            })
    if not rows:
        return None
    return pd.DataFrame(rows).sort_values(["algorithm", "silhouette_spread"], ascending=[True, False])


def criterion_comparison(
    summary: pd.DataFrame,
    max_noise_fraction: float = 0.3,
    max_clusters: int = 15,
) -> pd.DataFrame:
    """The best configuration chosen by each internal criterion, side by side (assignment 1.1.2).

    One row per (dataset, scope, criterion): ``scope`` is an algorithm (its best
    configuration) or ``"overall"`` (the best algorithm and configuration).
    ``all_criteria_agree`` is True when every criterion picked the same
    configuration for that scope. Only the internal criteria choose; ``ari_mean``
    is reported for reading the choice afterwards.
    """
    rows = []
    for criterion, higher_is_better in CRITERIA.items():
        column = f"{criterion}_mean"
        best = select_best(summary, criterion, max_noise_fraction, max_clusters)
        if best.empty:
            continue
        overall = (
            best.sort_values([column, "algorithm", "config_id"], ascending=[not higher_is_better, True, True])
            .groupby("dataset", sort=False).head(1)
            .assign(scope="overall")
        )
        for _, row in pd.concat([best.assign(scope=best["algorithm"]), overall]).iterrows():
            rows.append({
                "dataset": row["dataset"],
                "scope": row["scope"],
                "criterion": criterion,
                "algorithm": row["algorithm"],
                "config_id": row["config_id"],
                "criterion_value": row[column],
                **{f"{name}_mean": row[f"{name}_mean"] for name in CRITERIA},
                "ari_mean": row.get("ari_mean", np.nan),
            })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    choice = table["algorithm"] + "|" + table["config_id"]
    groups = table.assign(choice=choice).groupby(["dataset", "scope"])["choice"]
    table["all_criteria_agree"] = (groups.transform("nunique") == 1) & (
        groups.transform("size") == len(CRITERIA)
    )
    return table


def analysis_tables(
    runs: pd.DataFrame,
    summary: pd.DataFrame,
    max_noise_fraction: float = 0.3,
    max_clusters: int = 15,
) -> dict[str, pd.DataFrame]:
    """Tables answering the assignment's questions on parameters, cost, stopping rules and criteria."""
    tables: dict[str, pd.DataFrame] = {}
    successful = successful_runs(runs)

    if "algorithm" in successful:
        dbscan_runs = successful[successful["algorithm"] == "dbscan"]
        if not dbscan_runs.empty:
            tables["dbscan_search_algorithm_effect"] = _dbscan_search_algorithm_effect(dbscan_runs)

    if summary.empty:
        return tables

    if all(column in summary for column in _FCM_STUDY_COLUMNS):
        fcm = summary[(summary["algorithm"] == "fcm") & (summary["param_m"] == 2.0)
                      & (summary["param_init"] == "random_memberships")]
        if not fcm.empty and fcm["param_stop_criterion"].nunique() > 1:
            cols = ["n_iter_mean", "execution_time_mean", "objective_mean", "silhouette_mean", "ari_mean"]
            tables["fcm_stopping_study"] = (
                fcm.groupby(["param_stop_criterion", "param_tol"])[cols].mean().reset_index()
            )

    influence = _parameter_influence(summary)
    if influence is not None:
        tables["parameter_influence"] = influence

    if all(column in summary for column in _SELECTION_COLUMNS):
        comparison = criterion_comparison(summary, max_noise_fraction, max_clusters)
        if not comparison.empty:
            tables["criterion_comparison"] = comparison
    return tables


def run_scalability(
    dataset: PreparedDataset,
    best: pd.DataFrame,
    fractions: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    seeds: Sequence[int] = (0, 1, 2),
) -> pd.DataFrame:
    """Execution time of each algorithm's best configuration on random subsamples of the rows."""
    order = np.random.default_rng(0).permutation(dataset.n_samples)
    rows = []
    for fraction in fractions:
        idx = np.sort(order[: max(2, round(fraction * dataset.n_samples))])
        subset = replace(dataset, X=dataset.X[idx], y=dataset.y[idx], X_mixed=dataset.X_mixed[idx])
        for _, row in best.iterrows():
            algorithm = row["algorithm"]
            for seed in resolve_algorithm_seeds(algorithm, seeds):
                params = best_params(row)
                if seed is not None:
                    params["random_state"] = seed
                try:
                    result = fit_configuration(subset, algorithm, params)
                except (ValueError, RuntimeError):
                    continue
                rows.append({"dataset": dataset.name, "algorithm": algorithm, "n_samples": len(idx),
                             "n_features": subset.X.shape[1], "seed": seed,
                             "execution_time": result.execution_time})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return (frame.groupby(["dataset", "algorithm", "n_samples", "n_features"])["execution_time"]
            .agg(execution_time_mean="mean", execution_time_std=lambda s: s.std(ddof=0),
                 n_runs="count").reset_index())
