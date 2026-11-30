"""Derived analyses of a grid run: parameter influence, DBSCAN search algorithms,
FCM stopping rules and execution time versus the number of observations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from iml_project_v3.core.clustering.registry import SEEDED_ALGORITHMS
from iml_project_v3.experiments.aggregation import best_params
from iml_project_v3.experiments.execution import fit_configuration
from iml_project_v3.utils.preprocessing import PreparedDataset


def analysis_tables(runs: pd.DataFrame, summary: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tables answering the assignment's questions on parameters, cost and stopping rules."""
    tables: dict[str, pd.DataFrame] = {}
    ok = runs[runs["error"] == ""]

    db = ok[ok["algorithm"] == "dbscan"]
    if not db.empty:
        timing = (
            db.groupby(["param_metric", "param_algorithm"])["execution_time"]
            .agg(["mean", "std", "count"]).reset_index()
            .rename(columns={"mean": "execution_time_mean", "std": "execution_time_std",
                             "count": "n_configs"})
        )
        signature = db.assign(sig=db[["n_clusters", "n_noise"]].astype(str).agg("/".join, axis=1)
                              + "/" + db["ari"].round(10).astype(str))
        same = (signature.groupby(["param_metric", "param_eps", "param_min_samples"])["sig"].nunique() == 1)
        timing["identical_partitions_across_algorithms"] = timing["param_metric"].map(
            same.groupby(level=0).mean()
        )
        tables["dbscan_search_algorithm_effect"] = timing

    fcm = summary[(summary["algorithm"] == "fcm") & (summary.get("param_m") == 2.0)
                  & (summary.get("param_init") == "random_memberships")]
    if not fcm.empty and fcm["param_stop_criterion"].nunique() > 1:
        cols = ["n_iter_mean", "execution_time_mean", "objective_mean", "silhouette_mean", "ari_mean"]
        tables["fcm_stopping_study"] = (
            fcm.groupby(["param_stop_criterion", "param_tol"])[cols].mean().reset_index()
        )

    rows = []
    for algorithm, group in summary.groupby("algorithm", sort=False):
        params = [c for c in group.columns if c.startswith("param_")
                  and group[c].notna().any() and c != "param_categorical_features"]
        for col in params:
            values = group[col].astype(str)
            if values.nunique() < 2:
                continue
            by_value = group.groupby(values)[["silhouette_mean", "ari_mean", "execution_time_mean"]].mean()
            rows.append({
                "algorithm": algorithm,
                "parameter": col.removeprefix("param_"),
                "n_values": int(values.nunique()),
                "silhouette_spread": float(by_value["silhouette_mean"].max() - by_value["silhouette_mean"].min()),
                "ari_spread": float(by_value["ari_mean"].max() - by_value["ari_mean"].min()),
                "time_spread": float(by_value["execution_time_mean"].max()
                                     - by_value["execution_time_mean"].min()),
                "best_value_by_silhouette": by_value["silhouette_mean"].idxmax(),
            })
    if rows:
        tables["parameter_influence"] = (
            pd.DataFrame(rows).sort_values(["algorithm", "silhouette_spread"], ascending=[True, False])
        )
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
            for seed in seeds if algorithm in SEEDED_ALGORITHMS else [None]:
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
