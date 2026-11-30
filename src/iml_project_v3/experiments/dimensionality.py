"""PCA and Isomap analysis (assignment section 1.2).

``run_dimensionality_analysis`` does, for one data set:

1. Steps 1-2: plots the original data on its two highest-variance encoded
   attributes, coloured by class (the class is never used for fitting).
2. Steps 3-9: fits the own PCA, prints the mean vector, covariance matrix and
   eigenpairs (unsorted and sorted) to the console and to ``pca_report.txt``,
   projects the data, plots the new subspace, the scree plot and the
   reconstruction error for every k, and reports the reconstruction error of
   the chosen k (plus, for 0/1 encoded categorical columns, how often the
   rounded reconstruction gives back the original category).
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
from iml_project_v3.experiments.aggregation import select_best, summarize
from iml_project_v3.experiments.evaluation import ClusteringEvaluator, mean_pairwise_ari
from iml_project_v3.experiments.execution import (
    DEFAULT_SEEDS,
    config_params,
    fit_matrix,
    run_algorithm,
)
from iml_project_v3.utils.preprocessing import PreparedDataset, prepare_dataset
from iml_project_v3.utils.visualization import ClusteringVisualizer

ELIGIBLE_ALGORITHMS: tuple[str, ...] = ("kmeans", "kmeans++", "kprototypes")
ISOMAP_NEIGHBORS_SWEEP: tuple[int, ...] = (5, 10, 20, 40)


def choose_best_algorithm(
    dataset: PreparedDataset,
    best_configs: pd.DataFrame | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    k_values: Sequence[int] = tuple(range(2, 11)),
) -> tuple[str, dict[str, Any], float]:
    """Return ``(algorithm, params, mean silhouette)`` of the best eligible algorithm."""
    if best_configs is None or best_configs.empty:
        rows = []
        for algorithm in ELIGIBLE_ALGORITHMS:
            if algorithm == "kprototypes":
                grid = [{"n_clusters": k, "categorical_features": dataset.categorical_indices}
                        for k in k_values]
            else:
                grid = [{"n_clusters": k} for k in k_values]
            rows.extend(run_algorithm(dataset, algorithm, grid, seeds))
        runs = pd.DataFrame(rows)
        runs["error"] = runs["error"].fillna("")
        best_configs = select_best(summarize(runs))
    eligible = best_configs[best_configs["algorithm"].isin(ELIGIBLE_ALGORITHMS)]
    if eligible.empty:
        raise ValueError("No K-Means, K-Means++ or K-Prototypes configuration to choose from.")
    row = eligible.sort_values("silhouette_mean", ascending=False).iloc[0]
    return row["algorithm"], config_params(row["config_id"]), float(row["silhouette_mean"])


def _binary_column_agreement(X: np.ndarray, X_hat: np.ndarray) -> float:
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
    Z: np.ndarray,
    seeds: Sequence[int],
    evaluator: ClusteringEvaluator | None = None,
) -> tuple[pd.DataFrame, dict[str, list[np.ndarray]]]:
    """Cluster the original and the PCA-reduced data; one row per space with mean/std metrics."""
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
    labelings: dict[str, list[np.ndarray]] = {}
    rows = []
    for space, (X_fit, space_params) in spaces.items():
        records, labels_per_seed = [], []
        for seed in seeds:
            model = build_clusterer(algorithm, {**space_params, "random_state": seed})
            start = time.perf_counter()
            result = model.fit(X_fit).get_result()
            wall = time.perf_counter() - start
            metrics = evaluator.evaluate(dataset.X, result.labels, dataset.y).metrics
            own = evaluator.evaluate(X_fit, result.labels).metrics
            records.append({
                **{k: metrics[k] for k in ("silhouette", "davies_bouldin", "calinski_harabasz",
                                           "ari", "purity", "f_measure")},
                "silhouette_in_own_space": own["silhouette"],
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


def _plot_original_data(viz: ClusteringVisualizer, dataset: PreparedDataset, out_dir: Path) -> None:
    """Steps 1-2: the data on its two highest-variance encoded attributes, coloured by class."""
    top = np.argsort(dataset.X.var(axis=0))[::-1][:2]
    viz.plot_clusters(
        dataset.X[:, top], _class_names(dataset), f"{dataset.name}: original data (classes)",
        out_dir / "step2_original_data.png",
        x_label=dataset.feature_names[top[0]], y_label=dataset.feature_names[top[1]],
    )


def _pca_analysis(
    dataset: PreparedDataset,
    variance: float,
    viz: ClusteringVisualizer,
    out_dir: Path,
    say: Callable[[str], None],
) -> tuple[PCA, dict[str, Any]]:
    """Steps 3-9: fit the own PCA, print and save its report, plot it and summarise it."""
    X = dataset.X
    pca = PCA(n_components=variance).fit(X)
    Z = pca.transform(X)
    report = pca.report(dataset.feature_names)
    with np.printoptions(precision=4, suppress=True, linewidth=160):
        matrices = (
            f"\nOriginal data matrix ({X.shape[0]} x {X.shape[1]}), first 5 rows:\n{X[:5]}\n"
            f"\nStep 7 - transformed data ({X.shape[0]} x {pca.n_components_}), first 5 rows:\n"
            f"{Z[:5]}\n"
        )
    say(report + matrices)
    (out_dir / "pca_report.txt").write_text(report + matrices)

    n_features = X.shape[1]
    components = np.arange(1, n_features + 1)
    errors = pca.reconstruction_error_curve(X)
    retained = float(pca.cumulative_variance_ratio_[pca.n_components_ - 1])
    viz.plot_curves(
        components,
        {"explained variance ratio": pca.explained_variance_ratio_,
         "cumulative": pca.cumulative_variance_ratio_},
        "Principal component", "Variance ratio", out_dir / "pca_scree.png",
        f"{dataset.name}: PCA explained variance (k={pca.n_components_} keeps {retained:.0%})",
    )
    viz.plot_curves(
        components, {"MSE": errors}, "Number of components k",
        "Reconstruction MSE", out_dir / "pca_reconstruction_error.png",
        f"{dataset.name}: PCA reconstruction error",
    )
    viz.plot_clusters(
        pca.project(X, 2), _class_names(dataset),
        f"{dataset.name}: data in the first two principal components",
        out_dir / "step8_pca_subspace.png", x_label="PC1", y_label="PC2",
    )
    summary = {
        "n_features": n_features,
        "n_components": pca.n_components_,
        "n_components_rule": variance,
        "retained_variance": retained,
        "reconstruction_mse": pca.reconstruction_error(X),
        "reconstruction_mse_per_k": errors,
        "binary_columns_recovered_by_rounding": _binary_column_agreement(X, pca.inverse_transform(Z)),
        "execution_time": pca.execution_time_,
    }
    say(f"Step 9 - reconstruction MSE with k={pca.n_components_}: {summary['reconstruction_mse']:.6f}; "
        f"0/1 entries recovered by rounding: {summary['binary_columns_recovered_by_rounding']:.3f}")
    return pca, summary


def _resolve_clustering(
    dataset: PreparedDataset,
    algorithm: str | None,
    params: dict[str, Any] | None,
    best_configs: pd.DataFrame | None,
    say: Callable[[str], None],
) -> tuple[str, dict[str, Any]]:
    """The algorithm and parameters used on the original and reduced data (task 3)."""
    if algorithm is None:
        algorithm, params, silhouette = choose_best_algorithm(dataset, best_configs)
        say(f"Best of {', '.join(DISPLAY_NAMES[a] for a in ELIGIBLE_ALGORITHMS)} by mean silhouette: "
            f"{DISPLAY_NAMES[algorithm]} {params} (silhouette {silhouette:.4f})")
    elif algorithm not in ELIGIBLE_ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ELIGIBLE_ALGORITHMS}, got {algorithm!r}.")
    params = dict(params or {"n_clusters": len(dataset.class_names)})
    params.pop("random_state", None)
    if get_spec(algorithm).uses_mixed_data:
        params.setdefault("categorical_features", dataset.categorical_indices)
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
    viz: ClusteringVisualizer,
    dataset: PreparedDataset,
    pca_embedding: npt.NDArray[np.float64],
    isomap_embedding: npt.NDArray[np.float64],
    labelings: dict[str, list[np.ndarray]],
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
        viz.plot_dimensionality_comparison(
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
    log: Callable[[str], None] | None = print,
) -> dict[str, Any]:
    """Run the whole PCA/Isomap analysis for one data set; returns a JSON-friendly summary."""
    say = log or (lambda _: None)
    dataset = prepare_dataset(dataset_name, str(data_root), encoding)
    out_dir = Path(output_dir) / dataset.name / "dimensionality"
    out_dir.mkdir(parents=True, exist_ok=True)
    viz = ClusteringVisualizer()
    say(f"=== PCA / Isomap analysis: {dataset.summary()}")

    _plot_original_data(viz, dataset, out_dir)
    pca, pca_summary = _pca_analysis(dataset, variance, viz, out_dir, say)

    algorithm, params = _resolve_clustering(dataset, algorithm, params, best_configs, say)
    comparison, labelings = compare_spaces(dataset, algorithm, params, pca.transform(dataset.X), seeds)
    comparison.insert(0, "algorithm", algorithm)
    comparison.insert(1, "params", json.dumps(params))
    comparison.to_csv(out_dir / "clustering_original_vs_pca.csv", index=False)
    with pd.option_context("display.width", 200):
        say(comparison[["space", "n_features", "silhouette_mean", "ari_mean", "execution_time_mean",
                        "stability_ari_between_seeds", "agreement_ari_original_vs_pca"]]
            .round(4).to_string(index=False))

    isomap, isomap_embedding, sweep = _isomap_analysis(dataset.X, isomap_neighbors)
    pd.DataFrame(sweep).to_csv(out_dir / "isomap_neighbors_sweep.csv", index=False)
    _plot_pca_vs_isomap(
        viz, dataset, pca.project(dataset.X, 2), isomap_embedding, labelings,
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
    say(f"  -> {out_dir}\n")
    return summary
