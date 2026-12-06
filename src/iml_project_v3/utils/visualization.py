"""Visualization utilities for Work 3 clustering and dimensionality reduction.

Implements ``ClusteringVisualizer`` following Work 3 Team Work Plan section 6.
This module consumes precomputed arrays, labels, embeddings, and metric scores;
it never runs clustering, PCA, Isomap, or metric evaluation internally.

Headless rendering uses Matplotlib's object-oriented ``Figure`` and
``FigureCanvasAgg`` directly, avoiding global ``pyplot`` state or import-time
backend overrides. Every figure is saved at the visualizer's ``dpi``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from iml_project_v3.utils.labels import (
    NOISE_LABEL,
    as_label_vector,
    is_noise_label,
    unique_labels_ordered,
)
from iml_project_v3.utils.statistics import nan_mean_std
from iml_project_v3.utils.validation import (
    as_1d_float_array,
    as_feature_matrix,
    check_int,
    check_non_empty_str,
)

__all__ = ["DEFAULT_DPI", "ClusteringVisualizer", "cluster_color_map", "scatter_labeled"]

DEFAULT_DPI = 300
_NOISE_COLOR = "gray"
_NOISE_MARKER = "x"
_PLOT_RC_PARAMS = {
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
}


def cluster_color_map(unique_labels: list[Any]) -> dict[Any, Any]:
    """Map every non-noise label consistently to a colour in ``tab20``."""
    regular = [label for label in unique_labels if not is_noise_label(label)]
    cmap = matplotlib.colormaps["tab20"]
    return {label: cmap(index % 20) for index, label in enumerate(regular)}


def scatter_labeled(
    ax: Axes,
    embedding: npt.NDArray[np.float64],
    labels: npt.NDArray[Any],
    unique_labels: list[Any],
    color_map: dict[Any, Any],
) -> None:
    """Plot a 2-D embedding grouped by label, highlighting DBSCAN noise ``-1``."""
    for label in unique_labels:
        mask = labels == label
        if is_noise_label(label):
            ax.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                c=_NOISE_COLOR,
                marker=_NOISE_MARKER,
                s=25,
                alpha=0.75,
                label=f"Noise ({NOISE_LABEL})",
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


@contextmanager
def _figure_canvas(
    figsize: tuple[float, float],
    save_path: Path,
    *,
    dpi: int,
    bbox_inches: str | None = None,
) -> Iterator[Figure]:
    """Headless figure; on a clean exit it is laid out and saved, and it is always cleared."""
    with matplotlib.rc_context(_PLOT_RC_PARAMS):
        fig = Figure(figsize=figsize)
        FigureCanvasAgg(fig)
        try:
            yield fig
            fig.tight_layout()
            fig.savefig(save_path, dpi=dpi, bbox_inches=bbox_inches)
        finally:
            fig.clear()


class ClusteringVisualizer:
    """Create and save visualizations for Work 3 clustering experiments."""

    def __init__(self, dpi: int = DEFAULT_DPI) -> None:
        self.dpi = check_int("dpi", dpi, min_value=1)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(dpi={self.dpi})"

    def plot_original_data(
        self,
        X: npt.NDArray[np.float64],
        feature_names: list[str],
        save_path: str | Path,
        dimensions: tuple[int, int] = (0, 1),
        title: str = "Original data",
    ) -> Path:
        """Save a 2-D scatter plot of two selected original dataset features."""
        X_arr = as_feature_matrix(X, "X", min_cols=2)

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

        with _figure_canvas((8, 6), out_path, dpi=self.dpi) as fig:
            ax = fig.subplots()
            ax.scatter(X_arr[:, x_idx], X_arr[:, y_idx], alpha=0.7, s=18)
            ax.set_xlabel(feature_names[x_idx])
            ax.set_ylabel(feature_names[y_idx])
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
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
        X_arr = as_feature_matrix(X_2d, "X_2d", exact_cols=2)
        labels_arr = as_label_vector(labels, "labels", n_samples=X_arr.shape[0])
        out_path = _validate_save_path(save_path)

        unique_labels = unique_labels_ordered(labels_arr)
        color_map = cluster_color_map(unique_labels)

        with _figure_canvas((8, 6), out_path, dpi=self.dpi, bbox_inches="tight") as fig:
            ax = fig.subplots()
            scatter_labeled(ax, X_arr, labels_arr, unique_labels, color_map)
            ax.set_title(title)
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.grid(True, alpha=0.3)

            if len(unique_labels) <= 8:
                ax.legend(loc="best", frameon=True)
            else:
                # Place large legends outside the plot area so points stay visible.
                ax.legend(
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1.0),
                    borderaxespad=0.0,
                    ncol=1 if len(unique_labels) <= 15 else 2,
                    fontsize="small",
                )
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
        metric_label = check_non_empty_str("metric", metric)
        out_path = _validate_save_path(save_path)

        algorithm_names: list[str] = []
        mean_scores: list[float] = []
        std_scores: list[float] = []
        all_nan_flags: list[bool] = []
        for algorithm, scores in results.items():
            check_non_empty_str("algorithm name", algorithm)
            scores_arr = as_1d_float_array(scores, f"scores of {algorithm!r}", allow_nan=True)
            mean, std, n_valid = nan_mean_std(scores_arr.tolist())
            algorithm_names.append(algorithm)
            all_nan_flags.append(n_valid == 0)
            mean_scores.append(0.0 if n_valid == 0 else mean)
            std_scores.append(0.0 if n_valid == 0 else std)

        with _figure_canvas((9, 6), out_path, dpi=self.dpi) as fig:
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
            for position, is_na in zip(x_positions, all_nan_flags):
                if is_na:
                    ax.text(
                        position, 0.0, "N/A", ha="center", va="bottom",
                        fontsize="small", color="gray",
                    )
            ax.set_xticks(x_positions)
            ax.set_xticklabels(algorithm_names, rotation=30, ha="right")
            ax.set_xlabel("Clustering Algorithm")
            ax.set_ylabel(metric_label)
            ax.set_title(
                title if title is not None else f"Clustering Algorithm Comparison - {metric_label}"
            )
            ax.grid(axis="y", alpha=0.3)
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
        param_label = check_non_empty_str("parameter_name", parameter_name)
        metric_label = check_non_empty_str("metric_name", metric_name)
        out_path = _validate_save_path(save_path)
        params_arr = as_1d_float_array(parameter_values, "parameter_values")
        metrics_arr = as_1d_float_array(
            metric_values, "metric_values", allow_nan=True, require_any_finite=True
        )
        if params_arr.size != metrics_arr.size:
            raise ValueError("parameter_values and metric_values must have the same length.")

        with _figure_canvas((9, 6), out_path, dpi=self.dpi) as fig:
            ax = fig.subplots()
            ax.plot(params_arr, metrics_arr, marker="o", linestyle="-", linewidth=2, markersize=6)
            ax.set_xlabel(param_label)
            ax.set_ylabel(metric_label)
            ax.set_title(
                title
                if title is not None
                else f"Parameter Sensitivity: {param_label} vs {metric_label}"
            )
            ax.grid(True, alpha=0.3)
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
        original_arr = as_feature_matrix(original_embedding, "original_embedding", exact_cols=2)
        reduced_arr = as_feature_matrix(reduced_embedding, "reduced_embedding", exact_cols=2)
        if original_arr.shape[0] != reduced_arr.shape[0]:
            raise ValueError(
                "Both embeddings must have the same number of samples "
                f"({original_arr.shape[0]} vs {reduced_arr.shape[0]})."
            )
        labels_arr = as_label_vector(labels, "labels", n_samples=original_arr.shape[0])
        out_path = _validate_save_path(save_path)

        unique_labels = unique_labels_ordered(labels_arr)
        color_map = cluster_color_map(unique_labels)

        with _figure_canvas((14, 6), out_path, dpi=self.dpi, bbox_inches="tight") as fig:
            axes = fig.subplots(1, 2)
            for ax, embedding, panel_title in zip(
                axes, (original_arr, reduced_arr), (original_title, reduced_title)
            ):
                scatter_labeled(ax, embedding, labels_arr, unique_labels, color_map)
                ax.set_title(panel_title)
                ax.set_xlabel("Component 1")
                ax.set_ylabel("Component 2")
                ax.grid(True, alpha=0.3)

            handles, legend_labels = axes[0].get_legend_handles_labels()
            fig.legend(
                handles,
                legend_labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.02),
                ncol=min(max(len(unique_labels), 1), 6),
                frameon=True,
            )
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
        with _figure_canvas((width, 2.5 + 0.5 * counts.shape[0]), out_path, dpi=self.dpi) as fig:
            ax = fig.subplots()
            image = ax.imshow(counts, cmap="Blues", aspect="auto")
            fig.colorbar(image, ax=ax, label="Samples")
            ax.set_xticks(range(counts.shape[1]), [str(c) for c in cluster_labels])
            ax.set_yticks(range(counts.shape[0]), [str(c) for c in class_labels])
            has_noise = any(is_noise_label(c) for c in cluster_labels)
            ax.set_xlabel(f"Cluster ({NOISE_LABEL} = noise)" if has_noise else "Cluster")
            ax.set_ylabel("True class")
            ax.set_title(title)
            threshold = counts.max() / 2 if counts.max() > 0 else 0
            if counts.size <= 400:
                for (i, j), value in np.ndenumerate(counts):
                    ax.text(
                        j, i, f"{int(value)}", ha="center", va="center", fontsize=11,
                        color="white" if value > threshold else "black",
                    )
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
        ylim: tuple[float, float] | None = None,
    ) -> Path:
        """Line plot of one or more curves over the same x values (e.g. elbow, k-distance, variance).

        Curve values may contain NaN (gaps). ``std`` optionally gives a +/- band
        per curve (mean +/- std over seeds); ``ylim`` fixes the y-axis range so
        figures of different data sets share a scale.
        """
        out_path = _validate_save_path(save_path)
        x = as_1d_float_array(x_values, "x_values")
        if ylim is not None:
            ylim_values = as_1d_float_array(ylim, "ylim")
            if ylim_values.size != 2:
                raise ValueError(f"ylim must have 2 values (bottom, top), got {ylim_values.size}.")
            ylim = (float(ylim_values[0]), float(ylim_values[1]))
        if not curves:
            raise ValueError("curves cannot be empty.")
        check_non_empty_str("x_label", x_label)
        check_non_empty_str("y_label", y_label)
        series: dict[str, npt.NDArray[np.float64]] = {}
        bands: dict[str, npt.NDArray[np.float64]] = {}
        for name, values in curves.items():
            y = as_1d_float_array(values, f"curve {name!r}", allow_nan=True)
            if y.shape != x.shape:
                raise ValueError(f"Curve {name!r} has shape {y.shape}, expected {x.shape}.")
            series[name] = y
            if std is not None and name in std:
                std_values = as_1d_float_array(std[name], f"std of {name!r}", allow_nan=True)
                if std_values.shape != x.shape:
                    raise ValueError(f"std of {name!r} has shape {std_values.shape}, expected {x.shape}.")
                bands[name] = std_values

        with _figure_canvas((8, 5), out_path, dpi=self.dpi) as fig:
            ax = fig.subplots()
            marker = "o" if x.size <= 30 else None
            for name, y in series.items():
                (line,) = ax.plot(x, y, marker=marker, linewidth=2, markersize=5, label=name)
                if name in bands:
                    ax.fill_between(
                        x, y - bands[name], y + bands[name], color=line.get_color(), alpha=0.2
                    )
            if x.size <= 30 and np.allclose(x, np.round(x)):
                ax.set_xticks(x)
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            if len(series) > 1:
                ax.legend()
        return out_path
