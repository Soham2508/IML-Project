"""Clustering experiment runner (assignment tasks 2-8 and section 1.1.2).

For every data set and algorithm it runs the parameter grid of ``grids.py``
(seeded algorithms once per seed), evaluates each run and writes:

* ``all_experiments_results.csv``: one row per (configuration, seed) with
  parameters, metrics, number of clusters, noise and execution time;
* ``aggregated_results.csv``: mean and std over seeds per configuration;
* ``best_configurations.csv`` / ``.json``: the best configuration of each
  algorithm, chosen with an internal (label-free) criterion only;
* ``scalability_results.csv``: run time of the best configurations on 25-100 %
  of the rows; ``analysis/``: DBSCAN search-algorithm effect, FCM stopping
  study and parameter influence tables;
* plots: K/C selection curves, DBSCAN k-distance and eps sweeps, BIRCH
  threshold sweep, algorithm comparison bars and confusion matrices.

``analysis/criterion_comparison.csv`` puts the best configuration chosen by
each internal criterion side by side, to see whether the criteria agree.
``run_single_experiment`` runs one configuration (the ``single`` command).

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
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from iml_project_v3.core.clustering.registry import ALGORITHMS, DISPLAY_NAMES, get_spec
from iml_project_v3.core.pca import PCA
from iml_project_v3.experiments.aggregation import best_params, select_best, summarize
from iml_project_v3.experiments.analysis import analysis_tables, run_scalability
from iml_project_v3.experiments.evaluation import ClusteringEvaluator
from iml_project_v3.experiments.execution import (
    DEFAULT_SEEDS,
    normalize_error_column,
    prepare_algorithm_params,
    run_algorithm,
    run_single,
)
from iml_project_v3.experiments.grids import default_grid
from iml_project_v3.experiments.report_plots import make_plots, plot_scalability
from iml_project_v3.utils.arff_reader import resolve_dataset_dir
from iml_project_v3.utils.preprocessing import PreparedDataset, prepare_dataset
from iml_project_v3.utils.validation import check_int_sequence
from iml_project_v3.utils.visualization import ClusteringVisualizer

__all__ = [
    "BEST_CONFIGURATIONS_FILE",
    "RESULT_TABLES",
    "load_best_configurations",
    "run_clustering_experiments",
    "run_grids",
    "run_single_experiment",
]

BEST_CONFIGURATIONS_FILE = "best_configurations.csv"


def load_best_configurations(
    output_dir: str | Path, dataset_name: str, data_root: str | Path = "data"
) -> pd.DataFrame | None:
    """The ``best_configurations.csv`` a previous ``cluster`` run wrote for ``dataset_name``."""
    _, name = resolve_dataset_dir(dataset_name, data_root)
    path = Path(output_dir) / name / "clustering" / BEST_CONFIGURATIONS_FILE
    return pd.read_csv(path) if path.is_file() else None


RESULT_TABLES: tuple[str, ...] = (
    "all_experiments_results",
    "aggregated_results",
    "best_configurations",
    "scalability_results",
)
_LOGGED_COLUMNS = [
    "algorithm", "config_id", "n_clusters_mean", "silhouette_mean",
    "davies_bouldin_mean", "ari_mean", "purity_mean", "execution_time_mean",
]


def run_grids(
    dataset: PreparedDataset,
    algorithms: Sequence[str],
    seeds: Sequence[int],
    quick: bool = False,
    evaluator: ClusteringEvaluator | None = None,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """One row per (algorithm, configuration, seed); failed runs have a non-empty ``error``."""
    evaluator = evaluator or ClusteringEvaluator()
    rows: list[dict[str, Any]] = []
    for algorithm in algorithms:
        grid = default_grid(algorithm, dataset, quick=quick)
        rows.extend(run_algorithm(dataset, algorithm, grid, seeds, evaluator, log))
    return normalize_error_column(pd.DataFrame(rows))


def _write_dataset_outputs(
    out_dir: Path,
    tables: dict[str, pd.DataFrame],
    runs: pd.DataFrame,
    summary: pd.DataFrame,
    max_noise_fraction: float,
    max_clusters: int,
) -> None:
    for key, frame in tables.items():
        frame.to_csv(out_dir / f"{key}.csv", index=False)
    best = tables["best_configurations"]
    (out_dir / "best_configurations.json").write_text(json.dumps(
        {row["algorithm"]: best_params(row) for _, row in best.iterrows()}, indent=2
    ))
    analysis_dir = out_dir / "analysis"
    analysis_dir.mkdir(exist_ok=True)
    for key, frame in analysis_tables(runs, summary, max_noise_fraction, max_clusters).items():
        frame.to_csv(analysis_dir / f"{key}.csv", index=False)


def _write_combined_outputs(out_root: Path, per_dataset: list[dict[str, pd.DataFrame]]) -> None:
    """The same tables for all data sets together, as in Work 2."""
    for key in RESULT_TABLES:
        frames = [tables[key] for tables in per_dataset if key in tables and not tables[key].empty]
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(out_root / f"{key}.csv", index=False)


def run_clustering_experiments(
    datasets: Sequence[str],
    algorithms: Sequence[str] = ALGORITHMS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    output_dir: str | Path = "results/experiment_results_1",
    data_root: str | Path = "data",
    encoding: str = "ordinal",
    quick: bool = False,
    criterion: str = "silhouette",
    max_noise_fraction: float = 0.3,
    max_clusters: int = 15,
    plots: bool = True,
    scalability: bool = True,
    log: Callable[[str], None] | None = print,
) -> dict[str, pd.DataFrame]:
    """Run the grids of ``algorithms`` on ``datasets``; returns the best configurations per data set.

    Writes ``all_experiments_results.csv``, ``aggregated_results.csv`` and
    ``best_configurations.csv`` (file names of Work 2) for all data sets in
    ``output_dir`` and per data set in ``output_dir/<dataset>/clustering``.
    """
    for algorithm in algorithms:
        get_spec(algorithm)  # fail fast on unknown names
    seeds = check_int_sequence("seeds", seeds, min_value=0)
    evaluator = ClusteringEvaluator()
    visualizer = ClusteringVisualizer()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    best_by_dataset: dict[str, pd.DataFrame] = {}
    per_dataset_tables: list[dict[str, pd.DataFrame]] = []
    for name in datasets:
        dataset = prepare_dataset(name, str(data_root), encoding)
        out_dir = out_root / dataset.name / "clustering"
        out_dir.mkdir(parents=True, exist_ok=True)
        if log:
            log(dataset.summary())

        runs = run_grids(dataset, algorithms, seeds, quick, evaluator, log)
        summary = summarize(runs)
        best = select_best(
            summary, criterion=criterion, max_noise_fraction=max_noise_fraction,
            max_clusters=max_clusters,
        )
        tables = {"all_experiments_results": runs, "aggregated_results": summary,
                  "best_configurations": best}
        if scalability and not best.empty:
            tables["scalability_results"] = run_scalability(
                dataset, best, fractions=(0.5, 1.0) if quick else (0.25, 0.5, 0.75, 1.0),
                seeds=seeds[:1] if quick else seeds[:3],
            )
        _write_dataset_outputs(out_dir, tables, runs, summary, max_noise_fraction, max_clusters)
        if plots:
            make_plots(dataset, runs, summary, best, out_dir / "plots", evaluator,
                       seed=seeds[0], visualizer=visualizer)
            if "scalability_results" in tables:
                plot_scalability(tables["scalability_results"], dataset.name, out_dir / "plots",
                                 visualizer)
        if log:
            if best.empty:
                log("  (no eligible configurations)")
            else:
                with pd.option_context("display.width", 200, "display.max_colwidth", 70):
                    log(best[_LOGGED_COLUMNS].round(4).to_string(index=False))
            log(f"  -> {out_dir}\n")
        per_dataset_tables.append(tables)
        best_by_dataset[dataset.name] = best
    _write_combined_outputs(out_root, per_dataset_tables)
    return best_by_dataset


def run_single_experiment(
    dataset_name: str,
    algorithm: str,
    params: dict[str, Any],
    output_dir: str | Path = "results/experiment_results_1",
    data_root: str | Path = "data",
    encoding: str = "ordinal",
    log: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    """Run one configuration, print its metrics and plot its clusters on the first two PCs.

    ``params`` are the constructor parameters as given; mixed-data algorithms
    get the data set's categorical columns unless ``params`` sets them. Returns
    the result row (as in ``all_experiments_results.csv``).
    """
    log = log or (lambda _: None)
    dataset = prepare_dataset(dataset_name, str(data_root), encoding)
    run_params = prepare_algorithm_params(algorithm, dataset, params)
    log(dataset.summary())
    row, result, evaluation = run_single(dataset, algorithm, run_params)
    log(f"{DISPLAY_NAMES[algorithm]} {run_params}")
    for key, value in row.items():
        if not key.startswith("param_") and key not in ("dataset", "algorithm", "config_id"):
            log(f"  {key:>24s}: {value}")
    matrix = evaluation.metadata.get("confusion_matrix")
    if matrix is not None:
        log("  confusion matrix (rows = classes, columns = clusters):")
        log(json.dumps(matrix))
    if dataset.X.shape[1] >= 2:
        embedding = PCA(2).fit_transform(dataset.X)
        settings = "_".join(f"{k}-{v}" for k, v in sorted(params.items())) or "default"
        path = ClusteringVisualizer().plot_clusters(
            embedding, result.labels, f"{dataset.name}: {DISPLAY_NAMES[algorithm]} {params}",
            Path(output_dir) / dataset.name / "single" / f"{get_spec(algorithm).file_slug}_{settings}.png",
            x_label="PC1", y_label="PC2",
        )
        log(f"  plot: {path}")
    return row
