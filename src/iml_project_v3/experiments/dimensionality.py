"""PCA and Isomap analysis (assignment section 1.2).

``run_dimensionality_analysis`` does, for one data set:

1. Steps 1-2: plots the original data on its two highest-variance encoded
   attributes, coloured by class (the class is never used for fitting).
2. Steps 3-9: fits the own PCA, prints the mean vector, covariance matrix and
   eigenpairs (unsorted and sorted) to the console and to ``pca_report.txt``,
   projects the data, plots the new subspace, the scree plot and the
   reconstruction error for every k, and reports the reconstruction error of
   the chosen k, overall and on the numeric attributes only (plus, for 0/1
   encoded categorical columns, how often the rounded reconstruction gives
   back the original category: reconstructed codes are continuous scores, not
   observed categories).
3. Task 3: clusters the original and the PCA-reduced data with the best of
   K-Means, K-Means++ and K-Prototypes (tasks 4-6), over several seeds, and
   compares clustering quality, execution time, stability (mean pairwise ARI
   between seeds) and agreement between the two spaces.
4. Task 4: embeds the data in 2-D with PCA and Isomap and plots the classes,
   the clusters found on the original data and the clusters found on the
   reduced data in both embeddings. Isomap is also run for several
   ``n_neighbors`` to show its sensitivity.

"Best algorithm" means the highest mean silhouette (clustering quality,
label-free) among the eligible algorithms, taken from the clustering run's
``best_configurations.csv`` when given, otherwise from a small K sweep done here.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from iml_project_v3.core.clustering.registry import (
    DISPLAY_NAMES,
    build_clusterer,
    get_spec,
)
from iml_project_v3.core.isomap import IsomapEmbedder
from iml_project_v3.core.pca import PCA
from iml_project_v3.experiments.aggregation import CRITERIA, select_best, summarize
from iml_project_v3.experiments.evaluation import ClusteringEvaluator, mean_pairwise_ari
from iml_project_v3.experiments.execution import (
    DEFAULT_SEEDS,
    config_params,
    fit_matrix,
    normalize_error_column,
    prepare_algorithm_params,
    run_algorithm,
)
from iml_project_v3.utils.preprocessing import PreparedDataset, prepare_dataset
from iml_project_v3.utils.validation import check_int_sequence
from iml_project_v3.utils.visualization import ClusteringVisualizer

__all__ = [
    "ELIGIBLE_ALGORITHMS",
    "ISOMAP_NEIGHBORS_SWEEP",
    "choose_best_algorithm",
    "compare_spaces",
    "format_pca_report",
    "run_dimensionality_analysis",
]

ELIGIBLE_ALGORITHMS: tuple[str, ...] = ("kmeans", "kmeans++", "kprototypes")
ISOMAP_NEIGHBORS_SWEEP: tuple[int, ...] = (5, 10, 20, 40)


def _infer_criterion(best_configs: pd.DataFrame | None, criterion: str | None) -> str:
    """Resolve selection criterion from explicit argument, ``best_configs``, or default."""
    resolved = criterion
    if (
        resolved is None
        and best_configs is not None
        and not best_configs.empty
        and "selection_criterion" in best_configs.columns
    ):
        non_null = best_configs["selection_criterion"].dropna()
        if not non_null.empty:
            candidate = str(non_null.iloc[0]).split()[0]
            if candidate in CRITERIA:
                resolved = candidate
    if resolved is None:
        resolved = "silhouette"
    if resolved not in CRITERIA:
        raise ValueError(f"criterion must be one of {sorted(CRITERIA)}, got {resolved!r}.")
    return resolved


def choose_best_algorithm(
    dataset: PreparedDataset,
    best_configs: pd.DataFrame | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    k_values: Sequence[int] = tuple(range(2, 11)),
    criterion: str | None = None,
    eligible_algorithms: Sequence[str] = ELIGIBLE_ALGORITHMS,
) -> tuple[str, dict[str, Any], float]:
    """Return ``(algorithm, params, mean score)`` of the best eligible algorithm."""
    resolved_criterion = _infer_criterion(best_configs, criterion)
    if best_configs is None or best_configs.empty:
        rows = []
        for algorithm in eligible_algorithms:
            grid = [prepare_algorithm_params(algorithm, dataset, {"n_clusters": k}) for k in k_values]
            rows.extend(run_algorithm(dataset, algorithm, grid, seeds))
        best_configs = select_best(
            summarize(normalize_error_column(pd.DataFrame(rows))),
            criterion=resolved_criterion,
        )
    score_col = f"{resolved_criterion}_mean"
    eligible = best_configs[best_configs["algorithm"].isin(eligible_algorithms)]
    if score_col in eligible.columns:
        eligible = eligible[eligible[score_col].notna()]
    else:
        eligible = eligible.iloc[0:0]
    if eligible.empty:
        raise ValueError("No K-Means, K-Means++ or K-Prototypes configuration to choose from.")
    higher_is_better = CRITERIA[resolved_criterion]
    row = eligible.sort_values(
        [score_col, "algorithm", "config_id"],
        ascending=[not higher_is_better, True, True],
    ).iloc[0]
    return str(row["algorithm"]), config_params(row["config_id"]), float(row[score_col])


def format_pca_report(
    pca: PCA,
    feature_names: Sequence[str] | None = None,
    precision: int = 4,
    max_features: int = 30,
) -> str:
    """Console text of PCA steps 3-6: mean, covariance, eigenpairs (unsorted and sorted), chosen k."""
    if pca.mean_ is None:
        raise RuntimeError("PCA is not fitted; call fit() first.")
    d = pca.n_features_
    names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(d)]
    if len(names) != d:
        raise ValueError(f"feature_names has {len(names)} names for {d} features.")

    def fmt(a: npt.NDArray[np.float64]) -> str:
        with np.printoptions(precision=precision, suppress=True, linewidth=160, threshold=max_features**2):
            return np.array2string(a)

    lines = [
        f"PCA on {d} features",
        "",
        "Step 3 - mean vector:",
        *(f"  {name:>28s}: {value:.{precision}f}" for name, value in zip(names, pca.mean_)),
        "",
        f"Step 4 - covariance matrix ({d} x {d}):",
        fmt(pca.covariance_),
        "",
        "Step 5 - eigenvalues (numpy.linalg.eigh order):",
        fmt(pca.eigenvalues_unsorted_),
        "Step 5 - eigenvectors (columns, same order):",
        fmt(pca.eigenvectors_unsorted_),
        "",
        "Step 6 - eigenvalues sorted by decreasing value:",
        fmt(pca.eigenvalues_),
        "Step 6 - explained variance ratio / cumulative:",
        fmt(pca.explained_variance_ratio_),
        fmt(pca.cumulative_variance_ratio_),
        "Step 6 - sorted eigenvectors (columns):",
        fmt(pca.eigenvectors_),
        "",
        (
            f"Chosen k = {pca.n_components_} (n_components={pca.n_components!r}); "
            f"retained variance = {pca.cumulative_variance_ratio_[pca.n_components_ - 1]:.{precision}f}"
        ),
        f"Projection matrix W ({d} x {pca.n_components_}):",
        fmt(pca.projection_matrix_),
    ]
    return "\n".join(lines)


def _numeric_columns(dataset: PreparedDataset) -> list[int]:
    """Columns of ``dataset.X`` that encode numeric attributes (not categorical codes)."""
    roles = dataset.info.get("attribute_roles", {})
    return [j for j, name in enumerate(dataset.feature_names) if roles.get(name) == "numeric"]


def _binary_column_agreement(X: npt.NDArray[np.float64], X_hat: npt.NDArray[np.float64]) -> float:
    """Share of 0/1 entries (binary and one-hot columns) recovered by rounding the reconstruction."""
    binary = [j for j in range(X.shape[1]) if set(np.unique(X[:, j])) <= {0.0, 1.0}]
    if not binary:
        return float("nan")
    rounded = np.clip(np.round(X_hat[:, binary]), 0, 1)
    return float(np.mean(rounded == X[:, binary]))


def compare_spaces(
    dataset: PreparedDataset,
    algorithm: str,
    params: dict[str, Any],
    Z: npt.NDArray[np.float64],
    seeds: Sequence[int],
    evaluator: ClusteringEvaluator | None = None,
) -> tuple[pd.DataFrame, dict[str, list[npt.NDArray[np.int64]]]]:
    """Cluster the original and the PCA-reduced data; one row per space with mean/std metrics."""
    seeds = check_int_sequence("seeds", seeds, min_value=0)
    evaluator = evaluator or ClusteringEvaluator()
    spaces = {
        "original": (fit_matrix(algorithm, dataset), dict(params)),
        f"pca (k={Z.shape[1]})": (
            Z,
            # PCA components are numeric: a mixed-data algorithm sees no categorical column.
            {**params, "categorical_features": []}
            if get_spec(algorithm).uses_mixed_data
            else dict(params),
        ),
    }
    labelings: dict[str, list[npt.NDArray[np.int64]]] = {}
    rows = []
    for space, (X_fit, space_params) in spaces.items():
        records, labels_per_seed = [], []
        for seed in seeds:
            model = build_clusterer(algorithm, {**space_params, "random_state": seed})
            start = time.perf_counter()
            result = model.fit(X_fit).get_result()
            wall = time.perf_counter() - start
            metrics = evaluator.evaluate(dataset.X, result.labels, dataset.y).metrics
            own_space_metrics = evaluator.evaluate(X_fit, result.labels).metrics
            records.append({
                **{k: metrics[k] for k in ("silhouette", "davies_bouldin", "calinski_harabasz",
                                           "ari", "purity", "f_measure")},
                "silhouette_in_own_space": own_space_metrics["silhouette"],
                "execution_time": result.execution_time,
                "wall_time": wall,
                "n_clusters": result.n_clusters,
            })
            labels_per_seed.append(result.labels)
        frame = pd.DataFrame(records)
        row: dict[str, Any] = {"space": space, "n_features": X_fit.shape[1]}
        for col in frame.columns:
            row[f"{col}_mean"] = float(frame[col].mean())
            row[f"{col}_std"] = float(frame[col].std(ddof=0))
        row["stability_ari_between_seeds"] = mean_pairwise_ari(labels_per_seed)
        rows.append(row)
        labelings[space] = labels_per_seed
    original, reduced = labelings.values()
    agreement = float(np.mean([adjusted_rand_score(a, b) for a, b in zip(original, reduced)]))
    table = pd.DataFrame(rows)
    table["agreement_ari_original_vs_pca"] = agreement
    return table, labelings


def _class_names(dataset: PreparedDataset) -> npt.NDArray[np.object_]:
    return np.array([dataset.class_names[c] for c in dataset.y], dtype=object)


def _select_original_plot_columns(dataset: PreparedDataset) -> tuple[int, int]:
    """Pick two columns for Step 2: highest-variance numeric attributes, else distinct-attribute columns."""
    variances = dataset.X.var(axis=0)
    numeric = _numeric_columns(dataset)
    if len(numeric) >= 2:
        ranked = sorted(numeric, key=lambda idx: float(variances[idx]), reverse=True)
        return int(ranked[0]), int(ranked[1])
    order = np.argsort(variances)[::-1].tolist()
    first = int(order[0])
    first_attr = dataset.feature_names[first].split("=", 1)[0]
    second = next(
        (
            int(idx)
            for idx in order[1:]
            if dataset.feature_names[int(idx)].split("=", 1)[0] != first_attr
        ),
        int(order[1]),
    )
    return first, second


def _plot_original_data(
    visualizer: ClusteringVisualizer, dataset: PreparedDataset, out_dir: Path
) -> None:
    """Steps 1-2: the data on its two highest-variance numeric (or distinct) attributes, coloured by class."""
    idx_x, idx_y = _select_original_plot_columns(dataset)
    visualizer.plot_clusters(
        dataset.X[:, [idx_x, idx_y]], _class_names(dataset),
        f"{dataset.name}: original data (classes)", out_dir / "step2_original_data.png",
        x_label=dataset.feature_names[idx_x],
        y_label=dataset.feature_names[idx_y],
    )


def _pca_analysis(
    dataset: PreparedDataset,
    variance: float,
    visualizer: ClusteringVisualizer,
    out_dir: Path,
    log: Callable[[str], None],
) -> tuple[PCA, npt.NDArray[np.float64], dict[str, Any]]:
    """Steps 3-9: fit the own PCA, print and save its report, plot it and summarise it.

    Returns the fitted PCA, the reduced data ``Z`` and the summary.
    """
    X = dataset.X
    pca = PCA(n_components=variance)
    Z = pca.fit_transform(X)
    report = format_pca_report(pca, dataset.feature_names)
    with np.printoptions(precision=4, suppress=True, linewidth=160):
        matrices = (
            f"\nOriginal data matrix ({X.shape[0]} x {X.shape[1]}), first 5 rows:\n{X[:5]}\n"
            f"\nStep 7 - transformed data ({X.shape[0]} x {pca.n_components_}), first 5 rows:\n"
            f"{Z[:5]}\n"
        )
    log(report + matrices)
    (out_dir / "pca_report.txt").write_text(report + matrices)

    n_features = X.shape[1]
    components = np.arange(1, n_features + 1)
    errors = pca.reconstruction_error_curve(X)
    retained = float(pca.cumulative_variance_ratio_[pca.n_components_ - 1])
    visualizer.plot_curves(
        components,
        {"explained variance ratio": pca.explained_variance_ratio_,
         "cumulative": pca.cumulative_variance_ratio_},
        "Principal component", "Variance ratio", out_dir / "pca_scree.png",
        f"{dataset.name}: PCA explained variance (k={pca.n_components_} keeps {retained:.0%})",
    )
    visualizer.plot_curves(
        components, {"MSE": errors}, "Number of components k",
        "Reconstruction MSE", out_dir / "pca_reconstruction_error.png",
        f"{dataset.name}: PCA reconstruction error",
    )
    if n_features >= 2:
        visualizer.plot_clusters(
            pca.project(X, 2), _class_names(dataset),
            f"{dataset.name}: data in the first two principal components",
            out_dir / "step8_pca_subspace.png", x_label="PC1", y_label="PC2",
        )

    X_hat = pca.inverse_transform(Z)
    numeric = _numeric_columns(dataset)
    summary = {
        "n_features": n_features,
        "n_components": pca.n_components_,
        "n_components_rule": variance,
        "retained_variance": retained,
        "reconstruction_mse": errors[pca.n_components_ - 1],
        "reconstruction_mse_numeric": (
            float(np.mean((X[:, numeric] - X_hat[:, numeric]) ** 2)) if numeric else float("nan")
        ),
        "n_numeric_columns": len(numeric),
        "reconstruction_mse_per_k": errors,
        "binary_columns_recovered_by_rounding": _binary_column_agreement(X, X_hat),
        "execution_time": pca.execution_time_,
    }
    log(f"Step 9 - reconstruction MSE with k={pca.n_components_}: {summary['reconstruction_mse']:.6f} "
        f"(numeric attributes only: {summary['reconstruction_mse_numeric']:.6f}); "
        f"0/1 entries recovered by rounding: {summary['binary_columns_recovered_by_rounding']:.3f}")
    return pca, Z, summary


def _resolve_clustering(
    dataset: PreparedDataset,
    algorithm: str | None,
    params: dict[str, Any] | None,
    best_configs: pd.DataFrame | None,
    log: Callable[[str], None],
    criterion: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """The algorithm and parameters used on the original and reduced data (task 3)."""
    if algorithm is None:
        resolved_criterion = _infer_criterion(best_configs, criterion)
        algorithm, params, score = choose_best_algorithm(
            dataset, best_configs, criterion=resolved_criterion
        )
        log(f"Best of {', '.join(DISPLAY_NAMES[a] for a in ELIGIBLE_ALGORITHMS)} by mean {resolved_criterion}: "
            f"{DISPLAY_NAMES[algorithm]} {params} ({resolved_criterion} {score:.4f})")
    elif algorithm not in ELIGIBLE_ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ELIGIBLE_ALGORITHMS}, got {algorithm!r}.")
    elif params is None:
        has_in_best = (
            best_configs is not None
            and not best_configs.empty
            and (best_configs["algorithm"] == algorithm).any()
        )
        source = best_configs if has_in_best else None
        resolved_criterion = _infer_criterion(source, criterion)
        algorithm, params, score = choose_best_algorithm(
            dataset, source, criterion=resolved_criterion, eligible_algorithms=(algorithm,)
        )
        log(f"Selected {DISPLAY_NAMES[algorithm]} configuration by mean {resolved_criterion}: "
            f"{params} ({resolved_criterion} {score:.4f})")
    params = prepare_algorithm_params(algorithm, dataset, params)
    params.pop("random_state", None)
    return algorithm, params


def _isomap_analysis(
    X: npt.NDArray[np.float64], n_neighbors: int
) -> tuple[IsomapEmbedder, npt.NDArray[np.float64], list[dict[str, Any]]]:
    """Isomap with ``n_neighbors`` for the figures, plus a sweep over ``ISOMAP_NEIGHBORS_SWEEP``."""
    embedders: dict[int, IsomapEmbedder] = {}
    for k in sorted({n_neighbors, *ISOMAP_NEIGHBORS_SWEEP}):
        if k < X.shape[0] or k == n_neighbors:
            embedders[k] = IsomapEmbedder(n_components=2, n_neighbors=k)
            embedders[k].fit_transform(X)
    sweep = [
        {"n_neighbors": k, "reconstruction_error": e.reconstruction_error_,
         "execution_time": e.execution_time_, "warnings": " | ".join(e.warnings_)}
        for k, e in embedders.items()
        if k in ISOMAP_NEIGHBORS_SWEEP
    ]
    chosen = embedders[n_neighbors]
    return chosen, chosen.embedding_, sweep


def _plot_pca_vs_isomap(
    visualizer: ClusteringVisualizer,
    dataset: PreparedDataset,
    pca_embedding: npt.NDArray[np.float64],
    isomap_embedding: npt.NDArray[np.float64],
    labelings: dict[str, list[npt.NDArray[np.int64]]],
    algorithm: str,
    seed: int,
    n_neighbors: int,
    out_dir: Path,
) -> None:
    """Task 4: classes, clusters on the original data and clusters on the reduced data."""
    original_space, reduced_space = labelings
    title = DISPLAY_NAMES[algorithm]
    for labels, file_tag, caption in (
        (_class_names(dataset), "classes", "true classes"),
        (labelings[original_space][0], "clusters_original", f"{title} on original data (seed {seed})"),
        (labelings[reduced_space][0], "clusters_pca", f"{title} on {reduced_space} (seed {seed})"),
    ):
        visualizer.plot_dimensionality_comparison(
            pca_embedding, isomap_embedding, labels, out_dir / f"pca_vs_isomap_{file_tag}.png",
            original_title=f"PCA 2-D: {caption}",
            reduced_title=f"Isomap 2-D (n_neighbors={n_neighbors}): {caption}",
        )


def run_dimensionality_analysis(
    dataset_name: str,
    output_dir: str | Path = "results/experiment_results_1",
    data_root: str | Path = "data",
    encoding: str = "ordinal",
    variance: float = 0.9,
    algorithm: str | None = None,
    params: dict[str, Any] | None = None,
    best_configs: pd.DataFrame | None = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    isomap_neighbors: int = 10,
    criterion: str | None = None,
    log: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    """Run the whole PCA/Isomap analysis for one data set; returns a JSON-friendly summary."""
    seeds = check_int_sequence("seeds", seeds, min_value=0)
    log = log or (lambda _: None)
    dataset = prepare_dataset(dataset_name, str(data_root), encoding)
    out_dir = Path(output_dir) / dataset.name / "dimensionality"
    out_dir.mkdir(parents=True, exist_ok=True)
    visualizer = ClusteringVisualizer()
    log(f"=== PCA / Isomap analysis: {dataset.summary()}")
    has_2d = dataset.X.shape[1] >= 2
    if not has_2d:
        log("  (one encoded attribute: the 2-D scatter plots are skipped)")

    if has_2d:
        _plot_original_data(visualizer, dataset, out_dir)
    pca, Z, pca_summary = _pca_analysis(dataset, variance, visualizer, out_dir, log)

    algorithm, params = _resolve_clustering(
        dataset, algorithm, params, best_configs, log, criterion=criterion
    )
    comparison, labelings = compare_spaces(dataset, algorithm, params, Z, seeds)
    comparison.insert(0, "algorithm", algorithm)
    comparison.insert(1, "params", json.dumps(params))
    comparison.to_csv(out_dir / "clustering_original_vs_pca.csv", index=False)
    with pd.option_context("display.width", 200):
        log(comparison[["space", "n_features", "silhouette_mean", "ari_mean", "execution_time_mean",
                        "stability_ari_between_seeds", "agreement_ari_original_vs_pca"]]
            .round(4).to_string(index=False))

    isomap, isomap_embedding, sweep = _isomap_analysis(dataset.X, isomap_neighbors)
    pd.DataFrame(sweep).to_csv(out_dir / "isomap_neighbors_sweep.csv", index=False)
    if has_2d:
        _plot_pca_vs_isomap(
            visualizer, dataset, pca.project(dataset.X, 2), isomap_embedding, labelings,
            algorithm, seeds[0], isomap_neighbors, out_dir,
        )

    summary = {
        "dataset": dataset.name,
        "encoding": encoding,
        "pca": pca_summary,
        "clustering": {"algorithm": algorithm, "params": params,
                       "comparison": comparison.to_dict(orient="records")},
        "isomap": {**isomap.get_params(), "reconstruction_error": isomap.reconstruction_error_,
                   "execution_time": isomap.execution_time_, "warnings": isomap.warnings_,
                   "neighbors_sweep": sweep},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"  -> {out_dir}\n")
    return summary
