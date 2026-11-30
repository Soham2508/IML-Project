"""Visualization utilities for Work 3 clustering and dimensionality reduction.

Implements ``ClusteringVisualizer`` following Work 3 Team Work Plan section 6.
This module consumes precomputed arrays, labels, embeddings, and metric scores;
it never runs clustering, PCA, Isomap, or metric evaluation internally.

Headless rendering uses Matplotlib's object-oriented ``Figure`` and
``FigureCanvasAgg`` directly, avoiding global ``pyplot`` state or import-time
backend overrides.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

_NOISE_COLOR = "gray"
_NOISE_MARKER = "x"


def _validate_2d_numeric(
    array: Any,
    name: str,
    *,
    exact_cols: int | None = None,
    min_cols: int = 1,
) -> npt.NDArray[np.float64]:
    """Return a validated finite 2-D float64 view/array without mutating input."""
    if array is None:
        raise TypeError(f"{name} must be a 2-D numeric array, got None.")
    try:
        raw = np.asarray(array)
        if np.iscomplexobj(raw):
            raise TypeError(f"{name} must contain real numeric values, got complex.")
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{name} must be convertible to a float64 array: {exc}"
        ) from exc

    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be two-dimensional, got {arr.ndim}-D with shape {arr.shape}."
        )
    if arr.shape[0] == 0:
        raise ValueError(f"{name} cannot be empty.")
    if exact_cols is not None and arr.shape[1] != exact_cols:
        raise ValueError(
            f"{name} must contain exactly {exact_cols} columns, got {arr.shape[1]}."
        )
    if arr.shape[1] < min_cols:
        raise ValueError(
            f"{name} must contain at least {min_cols} features, got {arr.shape[1]}."
        )
    if not np.isfinite(arr.sum()) and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numerical values.")
    return arr


def _validate_labels(labels: Any, n_samples: int) -> npt.NDArray[Any]:
    """Validate 1-D discrete cluster or class labels matching ``n_samples``."""
    if labels is None:
        raise TypeError("labels must be a 1-D array-like, got None.")
    arr = np.asarray(labels)
    if arr.ndim != 1:
        raise ValueError(f"labels must be one-dimensional, got {arr.ndim}-D.")
    if arr.shape[0] != n_samples:
        raise ValueError(
            f"Number of labels ({arr.shape[0]}) must match number of samples ({n_samples})."
        )
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError("labels cannot contain NaN or infinite values.")
    if arr.dtype == object and any(v is None for v in arr):
        raise ValueError("labels cannot contain None values.")
    return arr


def _is_noise_label(label: Any) -> bool:
    """Return True iff ``label`` is the integer DBSCAN noise label ``-1``."""
    return (
        not isinstance(label, (bool, np.bool_))
        and isinstance(label, (int, np.integer))
        and int(label) == -1
    )


def _unique_labels_ordered(labels: npt.NDArray[Any]) -> list[Any]:
    """Return deterministic unique labels (sorted if comparable, else first-seen)."""
    try:
        return list(np.unique(labels))
    except TypeError:
        seen: dict[Any, None] = {}
        for item in labels.tolist():
            seen.setdefault(item, None)
        return list(seen)


def _cluster_color_map(unique_labels: list[Any]) -> dict[Any, Any]:
    """Map every non-noise label consistently to a colour in ``tab20``."""
    regular = [lbl for lbl in unique_labels if not _is_noise_label(lbl)]
    cmap = matplotlib.colormaps["tab20"]
    return {lbl: cmap(index % 20) for index, lbl in enumerate(regular)}


def _scatter_labeled(
    ax: Axes,
    embedding: npt.NDArray[np.float64],
    labels: npt.NDArray[Any],
    unique_labels: list[Any],
    color_map: dict[Any, Any],
) -> None:
    """Plot a 2-D embedding grouped by label, highlighting DBSCAN noise ``-1``."""
    for label in unique_labels:
        mask = labels == label
        if _is_noise_label(label):
            ax.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                c=_NOISE_COLOR,
                marker=_NOISE_MARKER,
                s=25,
                alpha=0.75,
                label="Noise (-1)",
            )
        else:
            caption = (
                f"Cluster {int(label)}"
                if not isinstance(label, (bool, np.bool_))
                and isinstance(label, (int, np.integer))
                else str(label)
            )
            ax.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                color=color_map[label],
                s=20,
                alpha=0.75,
                label=caption,
            )


def _validate_save_path(save_path: str | Path) -> Path:
    """Validate ``save_path``, ensure its parent directory exists, and return ``Path``."""
    if not isinstance(save_path, (str, Path)):
        raise TypeError(
            f"save_path must be a str or Path, got {type(save_path).__name__}."
        )
    if isinstance(save_path, str) and not save_path.strip():
        raise ValueError("save_path cannot be an empty string.")
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _validate_non_empty_str(value: Any, name: str) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


class ClusteringVisualizer:
    """Create and save visualizations for Work 3 clustering experiments."""

    def plot_original_data(
        self,
        X: npt.NDArray[np.float64],
        feature_names: list[str],
        save_path: str | Path,
        dimensions: tuple[int, int] = (0, 1),
        title: str = "Original data",
    ) -> Path:
        """Save a 2-D scatter plot of two selected original dataset features."""
        X_arr = _validate_2d_numeric(X, "X", min_cols=2)

        if (
            not isinstance(feature_names, (list, tuple))
            or len(feature_names) != X_arr.shape[1]
        ):
            raise ValueError(
                f"feature_names must have one name per column ({X_arr.shape[1]})."
            )
        if any(not isinstance(name, str) or not name.strip() for name in feature_names):
            raise ValueError("All feature names must be non-empty strings.")

        if (
            not isinstance(dimensions, tuple)
            or len(dimensions) != 2
            or any(
                isinstance(d, (bool, np.bool_))
                or not isinstance(d, (int, np.integer))
                or int(d) < 0
                or int(d) >= X_arr.shape[1]
                for d in dimensions
            )
            or int(dimensions[0]) == int(dimensions[1])
        ):
            raise ValueError(
                "dimensions must be a tuple of two distinct valid feature indices."
            )

        x_idx, y_idx = int(dimensions[0]), int(dimensions[1])
        out_path = _validate_save_path(save_path)

        fig = Figure(figsize=(8, 6))
        FigureCanvasAgg(fig)
        try:
            ax = fig.subplots()
            ax.scatter(X_arr[:, x_idx], X_arr[:, y_idx], alpha=0.7, s=18)
            ax.set_xlabel(feature_names[x_idx])
            ax.set_ylabel(feature_names[y_idx])
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_path, dpi=300)
        finally:
            fig.clear()
        return out_path

    def plot_clusters(
        self,
        X_2d: npt.NDArray[np.float64],
        labels: npt.NDArray[Any],
        title: str,
        save_path: str | Path,
        x_label: str = "Component 1",
        y_label: str = "Component 2",
    ) -> Path:
        """Save a 2-D scatter plot of clustering (or ground-truth) labels."""
        X_arr = _validate_2d_numeric(X_2d, "X_2d", exact_cols=2)
        labels_arr = _validate_labels(labels, X_arr.shape[0])
        out_path = _validate_save_path(save_path)

        unique_labels = _unique_labels_ordered(labels_arr)
        color_map = _cluster_color_map(unique_labels)

        fig = Figure(figsize=(8, 6))
        FigureCanvasAgg(fig)
        try:
            ax = fig.subplots()
            _scatter_labeled(ax, X_arr, labels_arr, unique_labels, color_map)
            ax.set_title(title)
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.grid(True, alpha=0.3)

            if len(unique_labels) <= 8:
                ax.legend(loc="best", frameon=True)
                fig.tight_layout()
            else:
                # Place large legends outside the plot area so points stay visible.
                ncol = 1 if len(unique_labels) <= 15 else 2
                ax.legend(
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1.0),
                    borderaxespad=0.0,
                    ncol=ncol,
                    fontsize="small",
                )
                fig.tight_layout()

            fig.savefig(out_path, dpi=300, bbox_inches="tight")
        finally:
            fig.clear()
        return out_path

    def plot_algorithm_comparison(
        self,
        results: dict[str, list[float]],
        metric: str,
        save_path: str | Path,
        title: str | None = None,
    ) -> Path:
        """Compare algorithms using mean bars and population std (ddof=0) error bars.

        Undefined ``NaN`` run values are ignored when computing mean and std
        (matching the evaluation aggregation contract). Algorithms whose runs
        are all ``NaN`` are plotted as ``0`` and annotated ``N/A``.
        """
        if not isinstance(results, dict) or not results:
            raise ValueError("results must be a non-empty dictionary.")
        metric_label = _validate_non_empty_str(metric, "metric")
        out_path = _validate_save_path(save_path)

        algorithm_names: list[str] = []
        mean_scores: list[float] = []
        std_scores: list[float] = []
        all_nan_flags: list[bool] = []

        for algorithm, scores in results.items():
            _validate_non_empty_str(algorithm, "algorithm name")
            try:
                raw = np.asarray(scores)
                if np.iscomplexobj(raw):
                    raise TypeError("scores cannot be complex")
                scores_arr = np.asarray(raw, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid scores for {algorithm!r}: {exc}") from exc

            if scores_arr.ndim != 1 or scores_arr.size == 0:
                raise ValueError(
                    f"{algorithm!r} must have a non-empty 1-D sequence of scores."
                )
            if np.any(np.isinf(scores_arr)):
                raise ValueError(f"{algorithm!r} contains infinite metric values.")

            finite = scores_arr[~np.isnan(scores_arr)]
            algorithm_names.append(algorithm)
            if finite.size == 0:
                mean_scores.append(0.0)
                std_scores.append(0.0)
                all_nan_flags.append(True)
            else:
                mean_scores.append(float(np.mean(finite)))
                std_scores.append(float(np.std(finite, ddof=0)))
                all_nan_flags.append(False)

        fig = Figure(figsize=(9, 6))
        FigureCanvasAgg(fig)
        try:
            ax = fig.subplots()
            x_positions = np.arange(len(algorithm_names))
            ax.bar(
                x_positions,
                mean_scores,
                yerr=std_scores,
                capsize=5,
                alpha=0.8,
                error_kw={"elinewidth": 1.5},
            )
            for pos, is_na in zip(x_positions, all_nan_flags):
                if is_na:
                    ax.text(
                        pos,
                        0.0,
                        "N/A",
                        ha="center",
                        va="bottom",
                        fontsize="small",
                        color="gray",
                    )

            ax.set_xticks(x_positions)
            ax.set_xticklabels(algorithm_names, rotation=30, ha="right")
            ax.set_xlabel("Clustering Algorithm")
            ax.set_ylabel(metric_label)
            ax.set_title(
                title
                if title is not None
                else f"Clustering Algorithm Comparison - {metric_label}"
            )
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_path, dpi=300)
        finally:
            fig.clear()
        return out_path

    def plot_parameter_sensitivity(
        self,
        parameter_values: list[float],
        metric_values: list[float],
        parameter_name: str,
        metric_name: str,
        save_path: str | Path,
        title: str | None = None,
    ) -> Path:
        """Plot metric sensitivity across parameter values in the supplied order.

        Undefined ``NaN`` metric values are allowed (rendered as gaps in the
        line) as long as at least one metric value is finite; ``±inf`` values
        are rejected.
        """
        param_label = _validate_non_empty_str(parameter_name, "parameter_name")
        metric_label = _validate_non_empty_str(metric_name, "metric_name")
        out_path = _validate_save_path(save_path)

        try:
            raw_params = np.asarray(parameter_values)
            raw_metrics = np.asarray(metric_values)
            if np.iscomplexobj(raw_params) or np.iscomplexobj(raw_metrics):
                raise TypeError("values cannot be complex")
            params_arr = np.asarray(raw_params, dtype=np.float64)
            metrics_arr = np.asarray(raw_metrics, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"parameter_values and metric_values must be numerical: {exc}"
            ) from exc

        if params_arr.ndim != 1 or metrics_arr.ndim != 1:
            raise ValueError("parameter_values and metric_values must be 1-D.")
        if params_arr.size == 0 or metrics_arr.size == 0:
            raise ValueError("parameter_values and metric_values cannot be empty.")
        if params_arr.size != metrics_arr.size:
            raise ValueError(
                "parameter_values and metric_values must have the same length."
            )
        if not np.all(np.isfinite(params_arr)):
            raise ValueError("parameter_values must be finite.")
        if np.any(np.isinf(metrics_arr)):
            raise ValueError("metric_values cannot contain infinite values.")
        if not np.any(np.isfinite(metrics_arr)):
            raise ValueError("metric_values must contain at least one finite value.")

        fig = Figure(figsize=(9, 6))
        FigureCanvasAgg(fig)
        try:
            ax = fig.subplots()
            ax.plot(
                params_arr,
                metrics_arr,
                marker="o",
                linestyle="-",
                linewidth=2,
                markersize=6,
            )
            ax.set_xlabel(param_label)
            ax.set_ylabel(metric_label)
            ax.set_title(
                title
                if title is not None
                else f"Parameter Sensitivity: {param_label} vs {metric_label}"
            )
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_path, dpi=300)
        finally:
            fig.clear()
        return out_path

    def plot_dimensionality_comparison(
        self,
        original_embedding: npt.NDArray[np.float64],
        reduced_embedding: npt.NDArray[np.float64],
        labels: npt.NDArray[Any],
        save_path: str | Path,
        original_title: str = "Original representation",
        reduced_title: str = "Reduced representation",
    ) -> Path:
        """Compare two 2-D embeddings side by side using a shared colour/legend map."""
        orig_arr = _validate_2d_numeric(
            original_embedding, "original_embedding", exact_cols=2
        )
        red_arr = _validate_2d_numeric(
            reduced_embedding, "reduced_embedding", exact_cols=2
        )
        if orig_arr.shape[0] != red_arr.shape[0]:
            raise ValueError(
                "Both embeddings must have the same number of samples "
                f"({orig_arr.shape[0]} vs {red_arr.shape[0]})."
            )
        labels_arr = _validate_labels(labels, orig_arr.shape[0])
        out_path = _validate_save_path(save_path)

        unique_labels = _unique_labels_ordered(labels_arr)
        color_map = _cluster_color_map(unique_labels)

        fig = Figure(figsize=(14, 6))
        FigureCanvasAgg(fig)
        try:
            axes = fig.subplots(1, 2)
            for ax, embedding, panel_title in zip(
                axes, (orig_arr, red_arr), (original_title, reduced_title)
            ):
                _scatter_labeled(ax, embedding, labels_arr, unique_labels, color_map)
                ax.set_title(panel_title)
                ax.set_xlabel("Component 1")
                ax.set_ylabel("Component 2")
                ax.grid(True, alpha=0.3)

            handles, legend_labels = axes[0].get_legend_handles_labels()
            ncol = min(max(len(unique_labels), 1), 6)
            fig.legend(
                handles,
                legend_labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.02),
                ncol=ncol,
                frameon=True,
            )
            fig.tight_layout()
            fig.savefig(out_path, dpi=300, bbox_inches="tight")
        finally:
            fig.clear()
        return out_path

    def plot_confusion_matrix(
        self,
        matrix: npt.ArrayLike,
        class_labels: list[Any],
        cluster_labels: list[Any],
        save_path: str | Path,
        title: str = "Classes vs clusters",
    ) -> Path:
        """Heatmap of a class (rows) x cluster (columns) contingency table with counts."""
        out_path = _validate_save_path(save_path)
        counts = np.asarray(matrix)
        if counts.ndim != 2 or counts.shape != (len(class_labels), len(cluster_labels)):
            raise ValueError(
                "matrix must be 2-D with shape (len(class_labels), len(cluster_labels))."
            )
        if counts.size == 0 or np.any(counts < 0):
            raise ValueError("matrix must be non-empty with non-negative counts.")

        width = min(4 + 0.6 * counts.shape[1], 18)
        fig = Figure(figsize=(width, 2.5 + 0.5 * counts.shape[0]))
        FigureCanvasAgg(fig)
        try:
            ax = fig.subplots()
            image = ax.imshow(counts, cmap="Blues", aspect="auto")
            fig.colorbar(image, ax=ax, label="Samples")
            ax.set_xticks(range(counts.shape[1]), [str(c) for c in cluster_labels])
            ax.set_yticks(range(counts.shape[0]), [str(c) for c in class_labels])
            ax.set_xlabel("Cluster (-1 = noise)")
            ax.set_ylabel("True class")
            ax.set_title(title)
            threshold = counts.max() / 2 if counts.max() > 0 else 0
            if counts.size <= 400:
                for (i, j), value in np.ndenumerate(counts):
                    ax.text(
                        j, i, f"{int(value)}", ha="center", va="center", fontsize=8,
                        color="white" if value > threshold else "black",
                    )
            fig.tight_layout()
            fig.savefig(out_path, dpi=200)
        finally:
            fig.clear()
        return out_path

    def plot_curves(
        self,
        x_values: npt.ArrayLike,
        curves: dict[str, npt.ArrayLike],
        x_label: str,
        y_label: str,
        save_path: str | Path,
        title: str,
        std: dict[str, npt.ArrayLike] | None = None,
    ) -> Path:
        """Line plot of one or more curves over the same x values (e.g. elbow, k-distance, variance).

        ``std`` optionally gives a +/- band per curve (mean +/- std over seeds).
        """
        out_path = _validate_save_path(save_path)
        x = np.asarray(x_values, dtype=np.float64)
        if x.ndim != 1 or x.size == 0:
            raise ValueError("x_values must be a non-empty 1-D array.")
        if not curves:
            raise ValueError("curves cannot be empty.")

        fig = Figure(figsize=(8, 5))
        FigureCanvasAgg(fig)
        try:
            ax = fig.subplots()
            for name, values in curves.items():
                y = np.asarray(values, dtype=np.float64)
                if y.shape != x.shape:
                    raise ValueError(f"Curve {name!r} has shape {y.shape}, expected {x.shape}.")
                marker = "o" if x.size <= 30 else None
                (line,) = ax.plot(x, y, marker=marker, linewidth=2, markersize=5, label=name)
                if std is not None and name in std:
                    s = np.asarray(std[name], dtype=np.float64)
                    ax.fill_between(x, y - s, y + s, color=line.get_color(), alpha=0.2)
            if x.size <= 30 and np.allclose(x, np.round(x)):
                ax.set_xticks(x)
            ax.set_xlabel(_validate_non_empty_str(x_label, "x_label"))
            ax.set_ylabel(_validate_non_empty_str(y_label, "y_label"))
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            if len(curves) > 1:
                ax.legend()
            fig.tight_layout()
            fig.savefig(out_path, dpi=200)
        finally:
            fig.clear()
        return out_path
