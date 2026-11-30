# Visualization module handover (Vinay's module — integration fixes)

This branch (`user/luisdavidantonio/visualization-fixes`) contains **only** the visualization module assigned to Vinay in `Work3_Team_Work_Plan.md` (section 6). Files owned by Soham (such as `pca.py`, `isomap.py`, `contracts.py`, preprocessing, and experiment runner) are intentionally excluded.

## 1. Files

| File | Contents |
|---|---|
| `src/work3/visualization/plots.py` | `ClusteringVisualizer` implementing all 5 methods of plan section 6.1 |
| `src/work3/visualization/__init__.py` | Package marker; exports nothing |
| `src/work3/__init__.py` | Placeholder package marker (preserve Soham's exports when integrating) |
| `tests/test_visualization.py` | 14 `unittest` tests covering all 5 methods, contracts, and edge cases |
| `src/work3/visualization/VISUALIZATION_HANDOVER.md` | This note |

## 2. Public interface confirmation

All five method names, parameter names, order, type annotations, defaults, and `Path` return types of `ClusteringVisualizer` match `Work3_Team_Work_Plan.md` section 6.1 **exactly**, verified automatically by `test_public_signatures_match_work_plan` in `tests/test_visualization.py`:

```python
ClusteringVisualizer.plot_original_data(X, feature_names, save_path, dimensions=(0, 1), title="Original data") -> Path
ClusteringVisualizer.plot_clusters(X_2d, labels, title, save_path, x_label="Component 1", y_label="Component 2") -> Path
ClusteringVisualizer.plot_algorithm_comparison(results, metric, save_path, title=None) -> Path
ClusteringVisualizer.plot_parameter_sensitivity(parameter_values, metric_values, parameter_name, metric_name, save_path, title=None) -> Path
ClusteringVisualizer.plot_dimensionality_comparison(original_embedding, reduced_embedding, labels, save_path, original_title="Original representation", reduced_title="Reduced representation") -> Path
```

No shared contracts were changed.

## 3. Minimal runnable usage example

Run directly from the project root (no `iml_project_v3.core.contracts` required):

```python
import sys
sys.path.insert(0, "src")

import numpy as np
from iml_project_v3.utils.visualization import ClusteringVisualizer

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 2))
X_reduced = X * 0.8
labels = np.array([0] * 45 + [1] * 45 + [-1] * 10, dtype=np.int64)

viz = ClusteringVisualizer()
viz.plot_original_data(X, ["x", "y"], "results/figures/original.png")
viz.plot_clusters(X, labels, "Example clusters", "results/figures/clusters.png")
viz.plot_algorithm_comparison(
    {"KMeans": [0.71, 0.74], "DBSCAN": [0.65, float("nan")]},
    metric="ARI",
    save_path="results/figures/comparison.png",
)
viz.plot_parameter_sensitivity(
    [0.2, 0.4, 0.6],
    [float("nan"), 0.55, 0.68],
    parameter_name="eps",
    metric_name="DBI",
    save_path="results/figures/sensitivity.png",
)
viz.plot_dimensionality_comparison(
    X, X_reduced, labels, "results/figures/dim_comparison.png"
)
```

## 4. Dependencies

- **NumPy** (`numpy==2.4.6`, already in `requirements.txt`).
- **Matplotlib** (`matplotlib>=3.7,<4`): required by Work Plan section 6.2 ("Use Matplotlib; Seaborn is not required"). It is already installed transitively via `seaborn==0.13.2` in the project environment, so no extra package install is needed; consider listing `matplotlib` explicitly in `requirements.txt` during final integration.

## 5. Implementation decisions & fixes applied

1. **`NaN` metric handling (plan §3, §5.2, §5.3):**
   - `plot_algorithm_comparison` ignores `NaN` run values when computing mean and population std (`ddof=0`), and annotates all-`NaN` algorithms as `"N/A"` (e.g., undefined DBI on single-cluster DBSCAN runs). Infinite values (`±inf`) raise `ValueError`.
   - `plot_parameter_sensitivity` allows `NaN` metric gaps (rendered as gaps by Matplotlib) as long as at least one value is finite; `±inf` and non-finite parameter values raise `ValueError`. Supplied parameter order is always preserved.
2. **Discrete label support & visual consistency (plan §6.1, §6.2):**
   - Both `plot_clusters` and `plot_dimensionality_comparison` accept arbitrary 1-D discrete labels (`npt.NDArray[Any]`, including string ground-truth classes such as `"black"`/`"white"` or `"absent"`/`"present"`).
   - Integer `-1` (DBSCAN noise) is consistently plotted as grey `"x"` (`"Noise (-1)"`), and non-noise clusters share a consistent `tab20` colour map across both methods. Legends with >8 groups are placed outside the axes so points remain unobstructed.
3. **Headless rendering without global side effects:**
   - Uses Matplotlib's object-oriented `Figure` + `FigureCanvasAgg` directly instead of import-time `matplotlib.use("Agg")` or global `pyplot` state, ensuring zero leaked figures and never calling `plt.show()`.
4. **Input validation & hygiene:**
   - Rejects `< 2` features in `plot_original_data`, wrong shapes, non-finite inputs, and complex arrays (`TypeError`); auto-creates parent directories; never mutates input arrays; uses LF line endings and passes `ruff` check/format.

## 6. Known limitations

- **2-D plots only:** All scatter methods plot 2-D representations (`(n_samples, 2)` or two chosen features of `X`), matching Plan §6.1. If 3-D embeddings are needed for the report (Work 3 PDF §1.2.1), a separate 3-D helper would be needed.
- **Numeric x-axis in `plot_parameter_sensitivity`:** `parameter_values` must be numeric (`list[float]`), so categorical parameter comparisons (e.g., DBSCAN `metric` or FCM `init`) should use `plot_algorithm_comparison` instead.
- **Axis labels in `plot_dimensionality_comparison`:** Both panels use `"Component 1"` / `"Component 2"` (fixed by the Plan §6.1 signature), which fits comparing two 2-D embeddings (e.g., PCA vs Isomap or PCA before/after reduction).
- **No confusion-matrix heatmap method:** Plan §6.1 defines these five methods only; confusion-matrix tables or heatmaps (PDF §1.1.2) should be added by Soham or as a coordinated extension if required.
- **Palette cycling above 20 clusters:** `tab20` cycles colours after 20 non-noise clusters (relevant mainly for BIRCH with `n_clusters=None`).

## 7. Verification & Plan 6.3 handover checklist

Run from the project root with `PYTHONPATH=src`:

```bash
PYTHONPATH=src python -m unittest tests.test_visualization -v
```

- All **14 tests** pass; `ruff check` and `ruff format --check` are clean; the usage example above runs as written.

**Plan 6.3 checklist:**

- [x] Exact signatures implemented.
- [x] Every plot saves to the supplied path and returns `Path`.
- [x] Parent directories created automatically.
- [x] Figures closed / cleared after saving (zero leaked `pyplot` figures).
- [x] Noise visually distinct (`-1` grey `"x"`).
- [x] Comparison plots show run variability (mean + population std `ddof=0`).
- [x] Tests verify output files and invalid-shape errors (including `< 2` features, `NaN`/`inf`, and string labels).
- [x] No edits to clustering, evaluation, preprocessing, contracts, PCA/Isomap, or runner.
