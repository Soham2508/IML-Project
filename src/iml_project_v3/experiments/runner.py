"""Clustering experiment runner (assignment tasks 2-8 and section 1.1.2).

For every data set and algorithm it runs the parameter grid of ``grids.py``
(seeded algorithms once per seed), evaluates each run and writes:

* ``runs.csv``: one row per (configuration, seed) with parameters, metrics,
  number of clusters, noise and execution time;
* ``summary.csv``: mean and std over seeds per configuration;
* ``best_configs.csv`` / ``best_configs.json``: the best configuration of each
  algorithm, chosen with an internal (label-free) criterion only;
* plots: K/C selection curves, DBSCAN k-distance and eps sweeps, BIRCH
  threshold sweep, algorithm comparison bars and confusion matrices.

Parameter selection never uses the class (assignment Task 1): the default
criterion is the mean silhouette, restricted to configurations with 2 to
``max_clusters`` clusters and at most ``max_noise_fraction`` noise. External metrics (ARI,
purity, F-measure, confusion matrix) are reported only after the choice.

All algorithms are evaluated on the same numeric representation
(``PreparedDataset.X``), K-Prototypes included (it is fitted on ``X_mixed``),
so internal metrics are comparable across algorithms.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iml_project_v3.core.clustering.birch import BIRCHClusterer
from iml_project_v3.core.clustering.dbscan import DBSCANClusterer, k_distance_curve
from iml_project_v3.core.clustering.fuzzy_cmeans import FuzzyCMeansClusterer
from iml_project_v3.core.clustering.kmeans import KMeansClusterer
from iml_project_v3.core.clustering.kmeans_plus_plus import KMeansPlusPlusClusterer
from iml_project_v3.core.clustering.kprototypes import KPrototypesClusterer
from iml_project_v3.core.contracts import ClusterResult, EvaluationResult
from iml_project_v3.experiments.evaluation import ClusteringEvaluator
from iml_project_v3.experiments.grids import ALGORITHMS, SEEDED_ALGORITHMS, default_grid
from iml_project_v3.utils.preprocessing import PreparedDataset, prepare_dataset
from iml_project_v3.utils.visualization import ClusteringVisualizer

CLUSTERERS: dict[str, Callable[..., Any]] = {
    "dbscan": DBSCANClusterer,
    "birch": BIRCHClusterer,
    "kmeans": KMeansClusterer,
    "kmeans++": KMeansPlusPlusClusterer,
    "kprototypes": KPrototypesClusterer,
    "fcm": FuzzyCMeansClusterer,
}
DISPLAY_NAMES: dict[str, str] = {
    "dbscan": "DBSCAN",
    "birch": "BIRCH",
    "kmeans": "K-Means",
    "kmeans++": "K-Means++",
    "kprototypes": "K-Prototypes",
    "fcm": "Fuzzy C-Means",
}
# Algorithm-specific values copied from ClusterResult.metadata into each run row.
EXTRA_METADATA: dict[str, tuple[str, ...]] = {
    "kmeans": ("inertia", "n_iter", "converged"),
    "kmeans++": ("inertia", "n_iter", "converged"),
    "kprototypes": ("cost", "gamma_used", "n_iter", "converged"),
    "fcm": ("objective", "partition_coefficient", "partition_entropy", "xie_beni", "n_iter", "converged"),
    "birch": ("n_subclusters",),
    "dbscan": (),
}
CRITERIA: dict[str, bool] = {  # metric -> higher is better
    "silhouette": True,
    "davies_bouldin": False,
    "calinski_harabasz": True,
}
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(10))


def build_clusterer(algorithm: str, params: dict[str, Any]) -> Any:
    if algorithm not in CLUSTERERS:
        raise ValueError(f"Unknown algorithm {algorithm!r}; choose from {ALGORITHMS}.")
    return CLUSTERERS[algorithm](**params)


def fit_matrix(algorithm: str, dataset: PreparedDataset) -> np.ndarray:
    """K-Prototypes clusters the mixed view; every other algorithm the numeric one."""
    return dataset.X_mixed if algorithm == "kprototypes" else dataset.X


def config_id(params: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in params.items() if k != "random_state"}, sort_keys=True)


def run_single(
    dataset: PreparedDataset,
    algorithm: str,
    params: dict[str, Any],
    evaluator: ClusteringEvaluator | None = None,
) -> tuple[dict[str, Any], ClusterResult, EvaluationResult]:
    """Fit one configuration and evaluate it; returns ``(row, cluster_result, evaluation)``."""
    evaluator = evaluator or ClusteringEvaluator()
    model = build_clusterer(algorithm, params).fit(fit_matrix(algorithm, dataset))
    result = model.get_result()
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
    for key in EXTRA_METADATA.get(algorithm, ()):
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
    run_seeds: Sequence[int | None] = seeds if algorithm in SEEDED_ALGORITHMS else [None]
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


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and population std (ddof=0) of every numeric column per configuration."""
    ok = runs[runs["error"] == ""] if "error" in runs else runs
    keys = ["dataset", "algorithm", "config_id"]
    param_cols = [c for c in ok.columns if c.startswith("param_")]
    numeric = [
        c for c in ok.columns
        if c not in keys + param_cols + ["seed", "error"] and pd.api.types.is_numeric_dtype(ok[c])
    ]
    grouped = ok.groupby(keys, sort=False, dropna=False)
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
        eligible.sort_values([column, "execution_time_mean"], ascending=[ascending, True])
        .groupby(["dataset", "algorithm"], sort=False)
        .head(1)
        .reset_index(drop=True)
    )
    best.insert(3, "selection_criterion", f"{criterion} ({'max' if CRITERIA[criterion] else 'min'})")
    return best


def best_params(best_row: pd.Series) -> dict[str, Any]:
    return json.loads(best_row["config_id"])


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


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
        "fcm": {"m": 2.0, "init": "random_memberships"},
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


def make_plots(
    dataset: PreparedDataset,
    runs: pd.DataFrame,
    summary: pd.DataFrame,
    best: pd.DataFrame,
    out_dir: Path,
    evaluator: ClusteringEvaluator | None = None,
) -> list[Path]:
    evaluator = evaluator or ClusteringEvaluator()
    viz = ClusteringVisualizer()
    plots: list[Path] = []
    name = dataset.name

    for metric, label in (
        ("silhouette", "Silhouette (higher is better)"),
        ("davies_bouldin", "Davies-Bouldin (lower is better)"),
        ("ari", "Adjusted Rand Index (after selection)"),
    ):
        ks, curves, stds = _k_curves(summary, metric)
        if curves:
            plots.append(viz.plot_curves(
                ks, curves, "Number of clusters K / C", label,
                out_dir / f"k_selection_{metric}.png", f"{name}: {label} vs K", std=stds,
            ))

    for algorithm, objective in (("kmeans", "inertia"), ("kmeans++", "inertia")):
        rows = _filter(summary, algorithm, metric="sqeuclidean").sort_values("param_n_clusters")
        if not rows.empty:
            plots.append(viz.plot_curves(
                rows["param_n_clusters"], {DISPLAY_NAMES[algorithm]: rows[f"{objective}_mean"]},
                "K", "SSE", out_dir / f"elbow_{algorithm.replace('+', 'p')}.png",
                f"{name}: {DISPLAY_NAMES[algorithm]} elbow curve",
                std={DISPLAY_NAMES[algorithm]: rows[f"{objective}_std"]},
            ))
    kp = summary[summary["algorithm"] == "kprototypes"]
    if not kp.empty:
        curves, stds = {}, {}
        for gamma, rows in kp.groupby(kp["param_gamma"].map(lambda g: "auto" if pd.isna(g) else g), sort=False):
            rows = rows.sort_values("param_n_clusters")
            curves[f"gamma={gamma}"] = rows["cost_mean"].tolist()
            stds[f"gamma={gamma}"] = rows["cost_std"].tolist()
            ks = rows["param_n_clusters"].tolist()
        if len({len(v) for v in curves.values()}) == 1:
            plots.append(viz.plot_curves(
                ks, curves, "K", "Huang cost", out_dir / "elbow_kprototypes.png",
                f"{name}: K-Prototypes cost vs K", std=stds,
            ))
    fcm = _filter(summary, "fcm", init="random_memberships")
    if not fcm.empty:
        for metric, label in (("xie_beni", "Xie-Beni (lower is better)"),
                              ("partition_coefficient", "Partition coefficient"),
                              ("silhouette", "Silhouette")):
            curves, ks = {}, []
            for m, rows in fcm.groupby("param_m", sort=True):
                rows = rows.sort_values("param_n_clusters")
                curves[f"m={m}"] = rows[f"{metric}_mean"].tolist()
                ks = rows["param_n_clusters"].tolist()
            if len({len(v) for v in curves.values()}) == 1:
                plots.append(viz.plot_curves(
                    ks, curves, "C", label, out_dir / f"fcm_{metric}.png",
                    f"{name}: Fuzzy C-Means {label} vs C and m",
                ))

    db = summary[summary["algorithm"] == "dbscan"]
    if not db.empty:
        min_samples_values = sorted(db["param_min_samples"].dropna().astype(int).unique())
        curves = {
            f"k={k}": k_distance_curve(dataset.X, min(k, dataset.n_samples))
            for k in min_samples_values
        }
        plots.append(viz.plot_curves(
            np.arange(dataset.n_samples), curves, "Points sorted by k-distance",
            "Distance to k-th neighbour (euclidean)", out_dir / "dbscan_k_distance.png",
            f"{name}: DBSCAN k-distance curves",
        ))
        auto = db[(db["param_algorithm"] == "auto") & (db["param_metric"] == "euclidean")]
        for metric, label in (("n_clusters", "Clusters found"), ("noise_fraction", "Noise fraction"),
                              ("silhouette", "Silhouette")):
            for k in min_samples_values:
                rows = auto[auto["param_min_samples"] == k].sort_values("param_eps")
                if len(rows) > 1:
                    plots.append(viz.plot_curves(
                        rows["param_eps"], {f"min_samples={k}": rows[f"{metric}_mean"]},
                        "eps", label, out_dir / f"dbscan_{metric}_ms{k}.png",
                        f"{name}: DBSCAN {label} vs eps (euclidean)",
                    ))

    birch = _filter(summary, "birch", n_clusters=None)
    if not birch.empty:
        for metric, label in (("n_clusters", "Clusters (n_clusters=None)"), ("silhouette", "Silhouette")):
            curves, xs = {}, []
            for factor, rows in birch.groupby("param_branching_factor", sort=True):
                rows = rows.sort_values("param_threshold")
                curves[f"branching_factor={int(factor)}"] = rows[f"{metric}_mean"].tolist()
                xs = rows["param_threshold"].tolist()
            if len({len(v) for v in curves.values()}) == 1:
                plots.append(viz.plot_curves(
                    xs, curves, "threshold", label, out_dir / f"birch_{metric}.png",
                    f"{name}: BIRCH {label} vs threshold",
                ))

    ok = runs[runs["error"] == ""]
    for metric in ("ari", "silhouette", "davies_bouldin", "purity", "execution_time"):
        values = {}
        for _, row in best.iterrows():
            seed_rows = ok[(ok["algorithm"] == row["algorithm"]) & (ok["config_id"] == row["config_id"])]
            values[DISPLAY_NAMES[row["algorithm"]]] = seed_rows[metric].astype(float).tolist()
        if values:
            plots.append(viz.plot_algorithm_comparison(
                values, metric, out_dir / f"comparison_{metric}.png",
                title=f"{name}: best configuration of each algorithm ({metric})",
            ))

    for _, row in best.iterrows():
        params = best_params(row)
        if row["algorithm"] in SEEDED_ALGORITHMS:
            params["random_state"] = 0
        model = build_clusterer(row["algorithm"], params).fit(fit_matrix(row["algorithm"], dataset))
        labels = model.get_result().labels
        matrix, classes, clusters = evaluator.confusion_matrix(dataset.y, labels)
        plots.append(viz.plot_confusion_matrix(
            matrix, [dataset.class_names[c] for c in classes], clusters,
            out_dir / f"confusion_{row['algorithm'].replace('+', 'p')}.png",
            title=f"{name}: {DISPLAY_NAMES[row['algorithm']]} (best config, seed 0)",
        ))
    return plots


def run_clustering_experiments(
    datasets: Sequence[str],
    algorithms: Sequence[str] = ALGORITHMS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    output_dir: str | Path = "results/work3",
    data_root: str | Path = "data",
    encoding: str = "ordinal",
    quick: bool = False,
    criterion: str = "silhouette",
    max_noise_fraction: float = 0.3,
    max_clusters: int = 15,
    plots: bool = True,
    log: Callable[[str], None] | None = print,
) -> dict[str, pd.DataFrame]:
    """Run the grids of ``algorithms`` on ``datasets``; returns the best configurations per data set."""
    unknown = set(algorithms) - set(ALGORITHMS)
    if unknown:
        raise ValueError(f"Unknown algorithms {sorted(unknown)}; choose from {ALGORITHMS}.")
    evaluator = ClusteringEvaluator()
    out_root = Path(output_dir)
    best_by_dataset: dict[str, pd.DataFrame] = {}
    for name in datasets:
        dataset = prepare_dataset(name, str(data_root), encoding)
        out_dir = out_root / dataset.name / "clustering"
        out_dir.mkdir(parents=True, exist_ok=True)
        if log:
            log(dataset.summary())
        rows: list[dict[str, Any]] = []
        for algorithm in algorithms:
            grid = default_grid(algorithm, dataset, quick=quick)
            rows.extend(run_algorithm(dataset, algorithm, grid, seeds, evaluator, log))
        runs = pd.DataFrame(rows)
        if "error" not in runs:
            runs["error"] = ""
        runs["error"] = runs["error"].fillna("")
        summary = summarize(runs)
        best = select_best(
            summary, criterion=criterion, max_noise_fraction=max_noise_fraction,
            max_clusters=max_clusters,
        )
        runs.to_csv(out_dir / "runs.csv", index=False)
        summary.to_csv(out_dir / "summary.csv", index=False)
        best.to_csv(out_dir / "best_configs.csv", index=False)
        (out_dir / "best_configs.json").write_text(json.dumps(
            {row["algorithm"]: best_params(row) for _, row in best.iterrows()}, indent=2
        ))
        if plots:
            make_plots(dataset, runs, summary, best, out_dir / "plots", evaluator)
        if log:
            cols = ["algorithm", "config_id", "n_clusters_mean", "silhouette_mean",
                    "davies_bouldin_mean", "ari_mean", "purity_mean", "execution_time_mean"]
            with pd.option_context("display.width", 200, "display.max_colwidth", 70):
                log(best[cols].round(4).to_string(index=False))
            log(f"  -> {out_dir}\n")
        best_by_dataset[dataset.name] = best
    return best_by_dataset
