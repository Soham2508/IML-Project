"""Figures of a grid run (K selection, parameter sweeps, comparisons, confusion matrices)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iml_project_v3.core.clustering.dbscan import k_distance_curve
from iml_project_v3.core.clustering.registry import DISPLAY_NAMES, SEEDED_ALGORITHMS
from iml_project_v3.experiments.aggregation import best_params
from iml_project_v3.experiments.evaluation import ClusteringEvaluator
from iml_project_v3.experiments.execution import fit_configuration
from iml_project_v3.experiments.grids import FCM_STOP_CRITERION, FCM_TOL
from iml_project_v3.utils.preprocessing import PreparedDataset
from iml_project_v3.utils.visualization import ClusteringVisualizer


def _filter(summary: pd.DataFrame, algorithm: str, **params: Any) -> pd.DataFrame:
    rows = summary[summary["algorithm"] == algorithm]
    for key, value in params.items():
        col = f"param_{key}"
        if col not in rows:
            return rows.iloc[0:0]
        rows = rows[rows[col].isna()] if value is None else rows[rows[col] == value]
    return rows


def _k_curves(summary: pd.DataFrame, metric: str) -> tuple[list[int], dict[str, list], dict[str, list]]:
    """Mean/std of ``metric`` vs K for the default configuration of each K-selecting algorithm."""
    defaults = {
        "kmeans": {"metric": "sqeuclidean"},
        "kmeans++": {"metric": "sqeuclidean"},
        "kprototypes": {"gamma": None},
        "fcm": {"m": 2.0, "init": "random_memberships", "stop_criterion": FCM_STOP_CRITERION,
                "tol": FCM_TOL},
    }
    curves: dict[str, list] = {}
    stds: dict[str, list] = {}
    ks: list[int] = []
    for algorithm, params in defaults.items():
        rows = _filter(summary, algorithm, **params).sort_values("param_n_clusters")
        if rows.empty or f"{metric}_mean" not in rows:
            continue
        if not ks:
            ks = rows["param_n_clusters"].astype(int).tolist()
        if rows["param_n_clusters"].astype(int).tolist() != ks:
            continue
        curves[DISPLAY_NAMES[algorithm]] = rows[f"{metric}_mean"].tolist()
        stds[DISPLAY_NAMES[algorithm]] = rows[f"{metric}_std"].tolist()
    return ks, curves, stds


def _grouped_curves(
    frame: pd.DataFrame,
    group_by: pd.Series | str,
    x_column: str,
    y_column: str,
    label: Callable[[Any], str],
    with_std: bool = False,
) -> tuple[list, dict[str, list], dict[str, list] | None] | None:
    """One curve per group (sorted by ``x_column``); ``None`` if there is nothing to plot
    (the algorithm was not run) or the groups have different lengths."""
    if frame.empty:
        return None
    curves: dict[str, list] = {}
    stds: dict[str, list] = {}
    xs: list = []
    for key, rows in frame.groupby(group_by, sort=isinstance(group_by, str)):
        rows = rows.sort_values(x_column)
        curves[label(key)] = rows[y_column].tolist()
        stds[label(key)] = rows[y_column.replace("_mean", "_std")].tolist()
        xs = rows[x_column].tolist()
    if not curves or len({len(v) for v in curves.values()}) != 1:
        return None
    return xs, curves, stds if with_std else None


def _plot_k_selection(viz: ClusteringVisualizer, summary: pd.DataFrame, name: str, out_dir: Path) -> list[Path]:
    plots = []
    for metric, label in (
        ("silhouette", "Silhouette (higher is better)"),
        ("davies_bouldin", "Davies-Bouldin (lower is better)"),
        ("ari", "Adjusted Rand Index (after selection)"),
        ("execution_time", "Execution time (s)"),
    ):
        ks, curves, stds = _k_curves(summary, metric)
        if curves:
            plots.append(viz.plot_curves(
                ks, curves, "Number of clusters K / C", label,
                out_dir / f"k_selection_{metric}.png", f"{name}: {label} vs K", std=stds,
            ))
    return plots


def _plot_objective_curves(viz: ClusteringVisualizer, summary: pd.DataFrame, name: str, out_dir: Path) -> list[Path]:
    """Elbow curves: SSE of K-Means / K-Means++ and Huang's cost of K-Prototypes per gamma."""
    plots = []
    for algorithm in ("kmeans", "kmeans++"):
        rows = _filter(summary, algorithm, metric="sqeuclidean").sort_values("param_n_clusters")
        if not rows.empty:
            display = DISPLAY_NAMES[algorithm]
            plots.append(viz.plot_curves(
                rows["param_n_clusters"], {display: rows["inertia_mean"]},
                "K", "SSE", out_dir / f"elbow_{algorithm.replace('+', 'p')}.png",
                f"{name}: {display} elbow curve", std={display: rows["inertia_std"]},
            ))
    kprototypes = summary[summary["algorithm"] == "kprototypes"]
    if not kprototypes.empty:
        gamma = kprototypes["param_gamma"].map(lambda g: "auto" if pd.isna(g) else g)
        grouped = _grouped_curves(
            kprototypes, gamma, "param_n_clusters", "cost_mean", lambda g: f"gamma={g}", with_std=True
        )
        if grouped:
            ks, curves, stds = grouped
            plots.append(viz.plot_curves(
                ks, curves, "K", "Huang cost", out_dir / "elbow_kprototypes.png",
                f"{name}: K-Prototypes cost vs K", std=stds,
            ))
    return plots


def _plot_fcm_validity(viz: ClusteringVisualizer, summary: pd.DataFrame, name: str, out_dir: Path) -> list[Path]:
    fcm = _filter(summary, "fcm", init="random_memberships", stop_criterion=FCM_STOP_CRITERION, tol=FCM_TOL)
    plots = []
    for metric, label in (("xie_beni", "Xie-Beni (lower is better)"),
                          ("partition_coefficient", "Partition coefficient"),
                          ("silhouette", "Silhouette")):
        grouped = _grouped_curves(fcm, "param_m", "param_n_clusters", f"{metric}_mean", lambda m: f"m={m}")
        if grouped:
            cs, curves, _ = grouped
            plots.append(viz.plot_curves(
                cs, curves, "C", label, out_dir / f"fcm_{metric}.png",
                f"{name}: Fuzzy C-Means {label} vs C and m",
            ))
    return plots


def _plot_dbscan(viz: ClusteringVisualizer, dataset: PreparedDataset, summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    """k-distance curves and the effect of eps on clusters, noise and silhouette."""
    dbscan = summary[summary["algorithm"] == "dbscan"]
    if dbscan.empty:
        return []
    name = dataset.name
    min_samples_values = sorted(dbscan["param_min_samples"].dropna().astype(int).unique())
    curves = {
        f"k={k}": k_distance_curve(dataset.X, min(k, dataset.n_samples)) for k in min_samples_values
    }
    plots = [viz.plot_curves(
        np.arange(dataset.n_samples), curves, "Points sorted by k-distance",
        "Distance to k-th neighbour (euclidean)", out_dir / "dbscan_k_distance.png",
        f"{name}: DBSCAN k-distance curves",
    )]
    euclidean = dbscan[(dbscan["param_algorithm"] == "auto") & (dbscan["param_metric"] == "euclidean")]
    for metric, label in (("n_clusters", "Clusters found"), ("noise_fraction", "Noise fraction"),
                          ("silhouette", "Silhouette")):
        for k in min_samples_values:
            rows = euclidean[euclidean["param_min_samples"] == k].sort_values("param_eps")
            if len(rows) > 1:
                plots.append(viz.plot_curves(
                    rows["param_eps"], {f"min_samples={k}": rows[f"{metric}_mean"]},
                    "eps", label, out_dir / f"dbscan_{metric}_ms{k}.png",
                    f"{name}: DBSCAN {label} vs eps (euclidean)",
                ))
    return plots


def _plot_birch(viz: ClusteringVisualizer, summary: pd.DataFrame, name: str, out_dir: Path) -> list[Path]:
    birch = _filter(summary, "birch", n_clusters=None)
    plots = []
    for metric, label in (("n_clusters", "Clusters (n_clusters=None)"), ("silhouette", "Silhouette")):
        grouped = _grouped_curves(
            birch, "param_branching_factor", "param_threshold", f"{metric}_mean",
            lambda factor: f"branching_factor={int(factor)}",
        )
        if grouped:
            thresholds, curves, _ = grouped
            plots.append(viz.plot_curves(
                thresholds, curves, "threshold", label, out_dir / f"birch_{metric}.png",
                f"{name}: BIRCH {label} vs threshold",
            ))
    return plots


def _plot_best_comparison(
    viz: ClusteringVisualizer, runs: pd.DataFrame, best: pd.DataFrame, name: str, out_dir: Path
) -> list[Path]:
    """Per-seed values of the best configuration of each algorithm, side by side."""
    successful = runs[runs["error"] == ""]
    plots = []
    for metric in ("ari", "silhouette", "davies_bouldin", "purity", "execution_time"):
        values = {}
        for _, row in best.iterrows():
            seed_rows = successful[
                (successful["algorithm"] == row["algorithm"]) & (successful["config_id"] == row["config_id"])
            ]
            values[DISPLAY_NAMES[row["algorithm"]]] = seed_rows[metric].astype(float).tolist()
        if values:
            plots.append(viz.plot_algorithm_comparison(
                values, metric, out_dir / f"comparison_{metric}.png",
                title=f"{name}: best configuration of each algorithm ({metric})",
            ))
    return plots


def _plot_confusion_matrices(
    viz: ClusteringVisualizer,
    dataset: PreparedDataset,
    best: pd.DataFrame,
    evaluator: ClusteringEvaluator,
    out_dir: Path,
) -> list[Path]:
    """Classes vs clusters of each best configuration (seed 0 for seeded algorithms)."""
    plots = []
    for _, row in best.iterrows():
        algorithm = row["algorithm"]
        params = best_params(row)
        if algorithm in SEEDED_ALGORITHMS:
            params["random_state"] = 0
        labels = fit_configuration(dataset, algorithm, params).labels
        matrix, classes, clusters = evaluator.confusion_matrix(dataset.y, labels)
        plots.append(viz.plot_confusion_matrix(
            matrix, [dataset.class_names[c] for c in classes], clusters,
            out_dir / f"confusion_{algorithm.replace('+', 'p')}.png",
            title=f"{dataset.name}: {DISPLAY_NAMES[algorithm]} (best config, seed 0)",
        ))
    return plots


def make_plots(
    dataset: PreparedDataset,
    runs: pd.DataFrame,
    summary: pd.DataFrame,
    best: pd.DataFrame,
    out_dir: Path,
    evaluator: ClusteringEvaluator | None = None,
) -> list[Path]:
    """Every figure of one data set's grid run; returns the written paths."""
    viz = ClusteringVisualizer()
    name = dataset.name
    return [
        *_plot_k_selection(viz, summary, name, out_dir),
        *_plot_objective_curves(viz, summary, name, out_dir),
        *_plot_fcm_validity(viz, summary, name, out_dir),
        *_plot_dbscan(viz, dataset, summary, out_dir),
        *_plot_birch(viz, summary, name, out_dir),
        *_plot_best_comparison(viz, runs, best, name, out_dir),
        *_plot_confusion_matrices(viz, dataset, best, evaluator or ClusteringEvaluator(), out_dir),
    ]


def plot_scalability(scaling: pd.DataFrame, dataset_name: str, out_dir: Path) -> Path | None:
    """Execution time of each best configuration versus the number of observations."""
    if scaling.empty:
        return None
    curves = {
        DISPLAY_NAMES[algorithm]: group.sort_values("n_samples")["execution_time_mean"].tolist()
        for algorithm, group in scaling.groupby("algorithm", sort=False)
    }
    sizes = sorted(scaling["n_samples"].unique())
    if any(len(values) != len(sizes) for values in curves.values()):
        return None
    return ClusteringVisualizer().plot_curves(
        sizes, curves, "Number of observations", "Execution time (s)",
        out_dir / "scalability_time_vs_n.png",
        f"{dataset_name}: execution time of the best configurations vs n",
    )
