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

import itertools
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from iml_project_v3.core.isomap import IsomapEmbedder
from iml_project_v3.core.pca import PCA
from iml_project_v3.experiments.evaluation import ClusteringEvaluator
from iml_project_v3.experiments.runner import (
    DEFAULT_SEEDS,
    DISPLAY_NAMES,
    build_clusterer,
    fit_matrix,
    run_algorithm,
    select_best,
    summarize,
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
    return row["algorithm"], json.loads(row["config_id"]), float(row["silhouette_mean"])


def _stability(labelings: list[np.ndarray]) -> float:
    pairs = list(itertools.combinations(labelings, 2))
    if not pairs:
        return float("nan")
    return float(np.mean([adjusted_rand_score(a, b) for a, b in pairs]))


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
            {**params, "categorical_features": []} if algorithm == "kprototypes" else dict(params),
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
        row["stability_ari_between_seeds"] = _stability(labels_per_seed)
        rows.append(row)
        labelings[space] = labels_per_seed
    original, reduced = labelings.values()
    agreement = float(np.mean([adjusted_rand_score(a, b) for a, b in zip(original, reduced)]))
    table = pd.DataFrame(rows)
    table["agreement_ari_original_vs_pca"] = agreement
    return table, labelings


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
    X = dataset.X
    class_labels = np.array([dataset.class_names[c] for c in dataset.y], dtype=object)
    say(f"=== PCA / Isomap analysis: {dataset.summary()}")

    # Steps 1-2: original data on the two highest-variance attributes.
    top = np.argsort(X.var(axis=0))[::-1][:2]
    viz.plot_clusters(
        X[:, top], class_labels, f"{dataset.name}: original data (classes)",
        out_dir / "step2_original_data.png",
        x_label=dataset.feature_names[top[0]], y_label=dataset.feature_names[top[1]],
    )

    # Steps 3-9: own PCA.
    pca = PCA(n_components=variance).fit(X)
    report = pca.report(dataset.feature_names)
    with np.printoptions(precision=4, suppress=True, linewidth=160):
        matrices = (
            f"\nOriginal data matrix ({X.shape[0]} x {X.shape[1]}), first 5 rows:\n{X[:5]}\n"
            f"\nStep 7 - transformed data ({X.shape[0]} x {pca.n_components_}), first 5 rows:\n"
            f"{pca.transform(X)[:5]}\n"
        )
    say(report + matrices)
    (out_dir / "pca_report.txt").write_text(report + matrices)

    Z = pca.transform(X)
    X_hat = pca.inverse_transform(Z)
    Z_vis = (X - pca.mean_) @ pca.eigenvectors_[:, :2]
    d = X.shape[1]
    errors = []
    for k in range(1, d + 1):
        W = pca.eigenvectors_[:, :k]
        errors.append(float(np.mean(((X - pca.mean_) - (X - pca.mean_) @ W @ W.T) ** 2)))
    viz.plot_curves(
        np.arange(1, d + 1),
        {"explained variance ratio": pca.explained_variance_ratio_,
         "cumulative": pca.cumulative_variance_ratio_},
        "Principal component", "Variance ratio", out_dir / "pca_scree.png",
        f"{dataset.name}: PCA explained variance (k={pca.n_components_} keeps "
        f"{pca.cumulative_variance_ratio_[pca.n_components_ - 1]:.0%})",
    )
    viz.plot_curves(
        np.arange(1, d + 1), {"MSE": errors}, "Number of components k",
        "Reconstruction MSE", out_dir / "pca_reconstruction_error.png",
        f"{dataset.name}: PCA reconstruction error",
    )
    viz.plot_clusters(
        Z_vis, class_labels, f"{dataset.name}: data in the first two principal components",
        out_dir / "step8_pca_subspace.png", x_label="PC1", y_label="PC2",
    )
    pca_summary = {
        "n_features": d,
        "n_components": pca.n_components_,
        "n_components_rule": variance,
        "retained_variance": float(pca.cumulative_variance_ratio_[pca.n_components_ - 1]),
        "reconstruction_mse": pca.reconstruction_error(X),
        "reconstruction_mse_per_k": errors,
        "binary_columns_recovered_by_rounding": _binary_column_agreement(X, X_hat),
        "execution_time": pca.execution_time_,
    }
    say(f"Step 9 - reconstruction MSE with k={pca.n_components_}: {pca_summary['reconstruction_mse']:.6f}; "
        f"0/1 entries recovered by rounding: {pca_summary['binary_columns_recovered_by_rounding']:.3f}")

    # Task 3: best clustering algorithm on original vs reduced data.
    if algorithm is None:
        algorithm, params, silhouette = choose_best_algorithm(dataset, best_configs)
        say(f"Best of {', '.join(DISPLAY_NAMES[a] for a in ELIGIBLE_ALGORITHMS)} by mean silhouette: "
            f"{DISPLAY_NAMES[algorithm]} {params} (silhouette {silhouette:.4f})")
    elif algorithm not in ELIGIBLE_ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ELIGIBLE_ALGORITHMS}, got {algorithm!r}.")
    params = dict(params or {"n_clusters": len(dataset.class_names)})
    params.pop("random_state", None)
    if algorithm == "kprototypes":
        params.setdefault("categorical_features", dataset.categorical_indices)
    comparison, labelings = compare_spaces(dataset, algorithm, params, Z, seeds)
    comparison.insert(0, "algorithm", algorithm)
    comparison.insert(1, "params", json.dumps(params))
    comparison.to_csv(out_dir / "clustering_original_vs_pca.csv", index=False)
    with pd.option_context("display.width", 200):
        say(comparison[["space", "n_features", "silhouette_mean", "ari_mean", "execution_time_mean",
                        "stability_ari_between_seeds", "agreement_ari_original_vs_pca"]]
            .round(4).to_string(index=False))

    # Task 4: PCA vs Isomap visualisations.
    isomap = IsomapEmbedder(n_components=2, n_neighbors=isomap_neighbors)
    embedding = isomap.fit_transform(X)
    sweep = []
    for k in ISOMAP_NEIGHBORS_SWEEP:
        if k < dataset.n_samples:
            embedder = IsomapEmbedder(2, k)
            embedder.fit_transform(X)
            sweep.append({"n_neighbors": k, "reconstruction_error": embedder.reconstruction_error_,
                          "execution_time": embedder.execution_time_,
                          "warnings": " | ".join(embedder.warnings_)})
    pd.DataFrame(sweep).to_csv(out_dir / "isomap_neighbors_sweep.csv", index=False)
    original_space, reduced_space = labelings
    title = DISPLAY_NAMES[algorithm]
    for labels, name, caption in (
        (class_labels, "classes", "true classes"),
        (labelings[original_space][0], "clusters_original", f"{title} on original data (seed {seeds[0]})"),
        (labelings[reduced_space][0], "clusters_pca", f"{title} on {reduced_space} (seed {seeds[0]})"),
    ):
        viz.plot_dimensionality_comparison(
            Z_vis, embedding, labels, out_dir / f"pca_vs_isomap_{name}.png",
            original_title=f"PCA 2-D: {caption}",
            reduced_title=f"Isomap 2-D (n_neighbors={isomap_neighbors}): {caption}",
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
