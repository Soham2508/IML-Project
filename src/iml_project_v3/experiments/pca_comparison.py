"""Compare own covariance PCA against scikit-learn PCA variants (Session 4, Slide 12).

Standalone experiment module comparing:

* ``Own PCA`` (:class:`iml_project_v3.core.pca.PCA`, covariance matrix);
* ``sklearn.decomposition.PCA`` (full SVD);
* ``sklearn.decomposition.IncrementalPCA`` (mini-batch SVD);
* ``sklearn.decomposition.KernelPCA`` (``linear``, ``rbf``, and ``poly`` kernels).

Run directly from the project root::

    python -m iml_project_v3.experiments.pca_comparison --output-dir results/experiment_results_3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.decomposition import IncrementalPCA, KernelPCA

from iml_project_v3.core.pca import PCA
from iml_project_v3.utils.labels import unique_labels_ordered
from iml_project_v3.utils.paths import get_next_experiment_dir
from iml_project_v3.utils.preprocessing import (
    DATASET_SPECS,
    VALID_ENCODINGS,
    PreparedDataset,
    prepare_dataset,
)
from iml_project_v3.utils.visualization import (
    DEFAULT_DPI,
    cluster_color_map,
    scatter_labeled,
)

__all__ = ["DEFAULT_KERNELS", "compare_pca_variants", "main", "run_pca_comparison"]

DEFAULT_KERNELS: tuple[str, ...] = ("linear", "rbf", "poly")


def _align_signs(reference: npt.NDArray[np.float64], target: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Flip column signs of ``target`` to match ``reference`` (eigenvector sign is arbitrary)."""
    aligned = target.copy()
    n_cols = min(reference.shape[1], aligned.shape[1])
    for j in range(n_cols):
        if float(np.dot(reference[:, j], aligned[:, j])) < 0.0:
            aligned[:, j] *= -1.0
    return aligned


def _pairwise_distance_corr(X: npt.NDArray[np.float64], Z: npt.NDArray[np.float64]) -> float:
    """Pearson correlation between pairwise Euclidean distances in ``X`` and in ``Z``."""
    d_orig = pdist(X, metric="euclidean")
    d_emb = pdist(Z, metric="euclidean")
    if d_orig.size == 0 or np.isclose(np.std(d_orig), 0.0) or np.isclose(np.std(d_emb), 0.0):
        return float("nan")
    return float(np.corrcoef(d_orig, d_emb)[0, 1])


def _reconstruction_mse(X: npt.NDArray[np.float64], X_hat: npt.NDArray[np.float64]) -> float:
    return float(np.mean((X - X_hat) ** 2))


def _plot_variants_2d(
    embeddings: dict[str, npt.NDArray[np.float64]],
    labels: npt.NDArray[Any],
    dataset_name: str,
    save_path: Path,
) -> Path:
    """Save a headless grid of 2-D projections for every compared PCA variant."""
    names = list(embeddings)
    n_plots = len(names)
    ncols = min(3, n_plots)
    nrows = int(np.ceil(n_plots / ncols))
    fig = Figure(figsize=(4.8 * ncols, 4.2 * nrows), dpi=DEFAULT_DPI)
    FigureCanvasAgg(fig)
    axes = np.atleast_1d(fig.subplots(nrows, ncols)).ravel()

    unique_labels = unique_labels_ordered(labels)
    color_map = cluster_color_map(unique_labels)
    for ax, name in zip(axes, names):
        emb = embeddings[name]
        scatter_labeled(ax, emb[:, :2], labels, unique_labels, color_map)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Comp 1")
        ax.set_ylabel("Comp 2")
        ax.grid(True, linestyle="--", alpha=0.3)
    for ax in axes[n_plots:]:
        ax.set_visible(False)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, legend_labels, loc="lower center", ncol=len(legend_labels), frameon=False)
    fig.suptitle(f"{dataset_name}: Own PCA vs. scikit-learn PCA variants (2-D)", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.95))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=DEFAULT_DPI)
    return save_path


def compare_pca_variants(
    dataset: PreparedDataset,
    variance: float = 0.9,
    batch_size: int | None = None,
    kernels: Sequence[str] = DEFAULT_KERNELS,
) -> tuple[pd.DataFrame, dict[str, npt.NDArray[np.float64]]]:
    """Fit Own PCA, sklearn PCA, IncrementalPCA, and KernelPCA on ``dataset.X``."""
    X = dataset.X
    n_samples, n_features = X.shape

    # 1. Own covariance-matrix PCA
    own = PCA(n_components=variance)
    t0 = time.perf_counter()
    Z_own = own.fit_transform(X)
    t_own = time.perf_counter() - t0
    k = own.n_components_
    k_vis = min(2, n_features)
    Z_own_2d = own.project(X, k_vis) if k < k_vis else Z_own[:, :k_vis]
    own_retained = float(own.cumulative_variance_ratio_[k - 1])
    own_mse = _reconstruction_mse(X, own.inverse_transform(Z_own))
    own_eigs = own.eigenvalues_[:k]

    rows: list[dict[str, Any]] = [
        {
            "dataset": dataset.name,
            "method": "Own PCA (covariance)",
            "n_features": n_features,
            "n_components": k,
            "retained_variance": own_retained,
            "reconstruction_mse": own_mse,
            "max_abs_projection_diff_vs_own": 0.0,
            "max_abs_eigenvalue_diff_vs_own": 0.0,
            "pairwise_dist_corr": _pairwise_distance_corr(X, Z_own),
            "execution_time": t_own,
        }
    ]
    embeddings_2d: dict[str, npt.NDArray[np.float64]] = {"Own PCA (covariance)": Z_own_2d}

    # 2. sklearn.decomposition.PCA
    sk_pca = SklearnPCA(n_components=k, svd_solver="full")
    t0 = time.perf_counter()
    Z_sk = sk_pca.fit_transform(X)
    t_sk = time.perf_counter() - t0
    Z_sk_aligned = _align_signs(Z_own, Z_sk)
    rows.append(
        {
            "dataset": dataset.name,
            "method": "sklearn PCA",
            "n_features": n_features,
            "n_components": k,
            "retained_variance": float(np.sum(sk_pca.explained_variance_ratio_)),
            "reconstruction_mse": _reconstruction_mse(X, sk_pca.inverse_transform(Z_sk)),
            "max_abs_projection_diff_vs_own": float(np.max(np.abs(Z_sk_aligned - Z_own))),
            "max_abs_eigenvalue_diff_vs_own": float(np.max(np.abs(sk_pca.explained_variance_ - own_eigs))),
            "pairwise_dist_corr": _pairwise_distance_corr(X, Z_sk),
            "execution_time": t_sk,
        }
    )
    if k < k_vis:
        Z_sk_2d = _align_signs(Z_own_2d, SklearnPCA(n_components=k_vis, svd_solver="full").fit_transform(X))
    else:
        Z_sk_2d = Z_sk_aligned[:, :k_vis]
    embeddings_2d["sklearn PCA"] = Z_sk_2d

    # 3. sklearn.decomposition.IncrementalPCA
    eff_batch = batch_size if batch_size is not None else max(k + 1, min(100, n_samples // 4))
    eff_batch = max(k, min(eff_batch, n_samples))
    inc_pca = IncrementalPCA(n_components=k, batch_size=eff_batch)
    t0 = time.perf_counter()
    Z_inc = inc_pca.fit_transform(X)
    t_inc = time.perf_counter() - t0
    Z_inc_aligned = _align_signs(Z_own, Z_inc)
    rows.append(
        {
            "dataset": dataset.name,
            "method": f"IncrementalPCA (batch={eff_batch})",
            "n_features": n_features,
            "n_components": k,
            "retained_variance": float(np.sum(inc_pca.explained_variance_ratio_)),
            "reconstruction_mse": _reconstruction_mse(X, inc_pca.inverse_transform(Z_inc)),
            "max_abs_projection_diff_vs_own": float(np.max(np.abs(Z_inc_aligned - Z_own))),
            "max_abs_eigenvalue_diff_vs_own": float(np.max(np.abs(inc_pca.explained_variance_ - own_eigs))),
            "pairwise_dist_corr": _pairwise_distance_corr(X, Z_inc),
            "execution_time": t_inc,
        }
    )
    if k < k_vis:
        Z_inc_2d = _align_signs(
            Z_own_2d, IncrementalPCA(n_components=k_vis, batch_size=max(k_vis, eff_batch)).fit_transform(X)
        )
    else:
        Z_inc_2d = Z_inc_aligned[:, :k_vis]
    embeddings_2d[f"IncrementalPCA (batch={eff_batch})"] = Z_inc_2d

    # 4. sklearn.decomposition.KernelPCA (for each kernel)
    for kernel in kernels:
        kpca = KernelPCA(n_components=k, kernel=kernel, fit_inverse_transform=True, random_state=0)
        t0 = time.perf_counter()
        Z_k = kpca.fit_transform(X)
        t_k = time.perf_counter() - t0
        Z_k_aligned = _align_signs(Z_own, Z_k)
        mse_k = _reconstruction_mse(X, kpca.inverse_transform(Z_k))
        label = f"KernelPCA ({kernel})"
        rows.append(
            {
                "dataset": dataset.name,
                "method": label,
                "n_features": n_features,
                "n_components": k,
                "retained_variance": float("nan"),
                "reconstruction_mse": mse_k,
                "max_abs_projection_diff_vs_own": float(np.max(np.abs(Z_k_aligned - Z_own))),
                "max_abs_eigenvalue_diff_vs_own": float("nan"),
                "pairwise_dist_corr": _pairwise_distance_corr(X, Z_k),
                "execution_time": t_k,
            }
        )
        if k < k_vis:
            Z_k_2d = _align_signs(
                Z_own_2d, KernelPCA(n_components=k_vis, kernel=kernel, random_state=0).fit_transform(X)
            )
        else:
            Z_k_2d = Z_k_aligned[:, :k_vis]
        embeddings_2d[label] = Z_k_2d

    return pd.DataFrame(rows), embeddings_2d


def run_pca_comparison(
    datasets: Sequence[str] = tuple(DATASET_SPECS),
    output_dir: str | Path = "results/experiment_results_1",
    data_root: str | Path = "data",
    encoding: str = "ordinal",
    variance: float = 0.9,
    batch_size: int | None = None,
    kernels: Sequence[str] = DEFAULT_KERNELS,
    plots: bool = True,
    log: Callable[[str], None] | None = print,
) -> pd.DataFrame:
    """Run the PCA-variant comparison across ``datasets`` and save tables and plots."""
    say = log or (lambda _: None)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []

    for name in datasets:
        dataset = prepare_dataset(name, str(data_root), encoding)
        out_dir = out_root / dataset.name / "pca_comparison"
        out_dir.mkdir(parents=True, exist_ok=True)
        table, embeddings_2d = compare_pca_variants(
            dataset, variance=variance, batch_size=batch_size, kernels=kernels
        )
        table.to_csv(out_dir / "pca_variants_comparison.csv", index=False)
        (out_dir / "summary.json").write_text(
            json.dumps(table.to_dict(orient="records"), indent=2, default=float)
        )
        if plots and dataset.X.shape[1] >= 2:
            class_labels = np.array([dataset.class_names[c] for c in dataset.y], dtype=object)
            _plot_variants_2d(embeddings_2d, class_labels, dataset.name, out_dir / "pca_variants_2d.png")
        say(f"=== PCA variant comparison: {dataset.name} (n={dataset.n_samples}, d={dataset.X.shape[1]})")
        with pd.option_context("display.width", 220, "display.max_columns", 20):
            say(table.drop(columns=["dataset"]).round(6).to_string(index=False))
        say(f"  -> {out_dir}\n")
        frames.append(table)

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not combined.empty:
        combined.to_csv(out_root / "pca_variants_comparison.csv", index=False)
    return combined


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare own covariance PCA against sklearn PCA, IncrementalPCA, and KernelPCA."
    )
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_SPECS))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--encoding", choices=VALID_ENCODINGS, default="ordinal")
    parser.add_argument("--variance", type=float, default=0.9)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--kernels", nargs="+", default=list(DEFAULT_KERNELS))
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out_dir = get_next_experiment_dir(args.output_dir) if args.output_dir == "results" else Path(args.output_dir)
    variance: float | int = int(args.variance) if args.variance >= 1 else args.variance
    print(f"Output folder: {out_dir}")
    run_pca_comparison(
        datasets=args.datasets,
        output_dir=out_dir,
        data_root=args.data_root,
        encoding=args.encoding,
        variance=variance,
        batch_size=args.batch_size,
        kernels=args.kernels,
        plots=not args.no_plots,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
