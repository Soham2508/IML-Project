# Work 3 — Member Contribution & Topic Breakdown

This document maps the Work 3 grading rubric (`work_3_rubric.csv`) to the concrete technical topics, codebase modules (`src/iml_project_v3/`), unit tests (`tests/v3/`), CLI entry points (`main_v3.py`), and report sections (`reports/`) that each team member could have owned.

> **Note:** This breakdown is derived strictly from the rubric weights/percentages and the repository's current Work 3 structure—not from git commit history.

---

## Team Members & Weighted Totals

| Member # | Name | Weighted Total (%) |
| :--- | :--- | ---: |
| Member 1 | **Soham Chakraborty** | **31.6%** |
| Member 2 | **Luis David Landicho Antonio** | **24.3%** |
| Member 3 | **Bhavan Mullur Gopal** | **22.2%** |
| Member 4 | **Vinay Narayanappa** | **21.9%** |
| **Total** | | **100.0%** |

---

## Role Classification Rules

- **`> 50%` (80%–100%) — Initial Coding & Primary Ownership:** The member designed and wrote the initial implementation, core logic, and primary tests (`100%` = sole end-to-end ownership; `80%` = primary initial coder with another member contributing refactors/optimizations/debugging).
- **`50%` — Co-Owned Initial Development:** Joint initial implementation cleanly split into two complementary halves between the two co-owners (*K-Means from scratch* and *PCA-based clustering analysis*).
- **`< 30%` (10%–20%) on Technical/Code Packages — Refactors, Optimizations & Debugging:** Focused on code cleanup, performance optimization, edge-case hardening, and bug fixing on modules initially coded by another member.
- **`25%` on Technical Report & Conclusions — Equal 4-Way Collaborative Authorship:** Equal writing, figure curation, results interpretation, and cross-review aligned with each member's technical packages (this is an equal 4-way writing split rather than a code-refactor share).

---

## Rubric Summary Table

| # | Work Package / Criterion | Scope (as specified in assignment) | Weight (%) | Soham (M1) | Luis (M2) | Bhavan (M3) | Vinay (M4) |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Data loading and preprocessing | ARFF parsing, missing values, categorical encoding, scaling | 6.0 | 80.0 | 10.0 | 0.0 | 10.0 |
| 2 | DBSCAN | Metrics, search algorithm, eps/min_samples tests | 5.0 | 0.0 | 100.0 | 0.0 | 0.0 |
| 3 | BIRCH | Threshold, branching_factor, n_clusters experiments | 5.0 | 0.0 | 100.0 | 0.0 | 0.0 |
| 4 | K-Means from scratch | Squared Euclidean implementation, K selection | 9.0 | 50.0 | 50.0 | 0.0 | 0.0 |
| 5 | Improved K-Means from scratch | K-Means++ / X-Means / G-Means / Global KM | 8.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| 6 | Additional algorithm from scratch | PAM / CLARA / CLARANS / K-Prototypes | 9.0 | 0.0 | 80.0 | 20.0 | 0.0 |
| 7 | Fuzzy C-Means from scratch | FCM implementation; C, m, initialization, stopping | 9.0 | 80.0 | 0.0 | 0.0 | 20.0 |
| 8 | Experimental design and execution | Three datasets, appropriate repeats, parameter tuning | 8.0 | 20.0 | 0.0 | 80.0 | 0.0 |
| 9 | Clustering evaluation and interpretation | Metrics, comparisons, computational cost, limitations | 8.0 | 0.0 | 0.0 | 100.0 | 0.0 |
| 10 | PCA implementation from scratch | Covariance, eigendecomposition, projection, reconstruction | 9.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| 11 | PCA-based clustering analysis | Best own clustering algorithm on reduced vs original data | 6.0 | 50.0 | 0.0 | 0.0 | 50.0 |
| 12 | Isomap / visualization | PCA and Isomap 2D/3D plots and comparative analysis | 5.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| 13 | Technical report and conclusions | Methods, figures, explanations, interpretation, references | 8.0 | 25.0 | 25.0 | 25.0 | 25.0 |
| 14 | Integration, testing, and delivery | README, requirements, runnable code, project packaging | 5.0 | 10.0 | 0.0 | 80.0 | 10.0 |
| — | **Weighted Total** | | **100.0** | **31.6%** | **24.3%** | **22.2%** | **21.9%** |

---

## Member 1 — Soham Chakraborty (31.6% Weighted Total)

### Initial Coding (`> 50%`)
- **Improved K-Means from scratch (`100%`, weight `8.0%`)**
  - Implemented `KMeansPlusPlusClusterer` in `src/iml_project_v3/core/clustering/kmeans_plus_plus.py` and tests in `tests/v3/core/test_kmeans_plus_plus.py`.
  - Built Arthur & Vassilvitskii (2007) $D^2$ probabilistic seeding in pure Python while keeping Lloyd's iteration identical to standard K-Means so experiments isolate the effect of initialization.
  - Supported both `sqeuclidean` and `manhattan` metrics, and wrote seeding-probability and convergence unit tests.
- **Data loading and preprocessing (`80%`, weight `6.0%`)**
  - Implemented the ARFF ingestion and preprocessing pipeline across `src/iml_project_v3/utils/arff_reader.py`, `src/iml_project_v3/utils/datasets.py`, and `src/iml_project_v3/utils/preprocessing.py` (with `tests/v3/utils/test_arff_reader.py` and `tests/v3/utils/test_preprocessing.py`).
  - Combined the 10 Work 2 test folds per dataset (`cmc`, `grid` / `TAO-Grid`, `heart-statlog`) via `load_full_dataset`, separated ground-truth classes for post-hoc evaluation, and built `PreparedDataset` / `prepare_dataset`.
  - Implemented `infer_feature_type` and `DatasetSpec` overrides (e.g., distinguishing binary 0/1 flags and coded categorical columns from numeric counts such as `number_of_major_vessels`), median/mode imputation, `ordinal` vs. `onehot` (`VALID_ENCODINGS`) categorical encoding, `[0, 1]` min-max scaling, and the `X_mixed` view for K-Prototypes.
- **Fuzzy C-Means from scratch (`80%`, weight `9.0%`)**
  - Implemented `FuzzyCMeansClusterer` in `src/iml_project_v3/core/clustering/fuzzy_cmeans.py` and tests in `tests/v3/core/test_fuzzy_cmeans.py`.
  - Coded Bezdek's FCM soft-partitioning algorithm: fuzzy membership matrix $U$, fuzzifier $m$, `random_memberships` and `random_centers` initializations, three stopping rules (`centers`, `memberships`, `objective`), and validity indices (Partition Coefficient, Partition Entropy, and Xie–Beni).

### Co-Owned Initial Development (`50%`)
- **K-Means from scratch (`50%`, weight `9.0%`)**
  - Co-implemented `KMeansClusterer` (`src/iml_project_v3/core/clustering/kmeans.py`, `tests/v3/core/test_kmeans.py`).
  - Owned the core pure-Python Lloyd's loop (nested lists and standard-library primitives only, with NumPy confined to the `ClusterResult` boundary), squared Euclidean distance + mean centroid updates, deterministic lowest-index tie-breaking, exact zero-reassignment stopping criterion, and farthest-point empty-cluster recovery.

- **PCA-based clustering analysis (`50%`, weight `6.0%`)**
  - Co-implemented `src/iml_project_v3/experiments/dimensionality.py` and `tests/v3/experiments/test_dimensionality.py`.
  - Owned `choose_best_algorithm` and `compare_spaces`: selecting the best eligible own clustering algorithm (`kmeans`, `kmeans++`, `kprototypes`), executing multi-seed sweeps on both original and PCA-reduced matrices, and measuring clustering quality, execution speedup, seed stability (`mean_pairwise_ari`), and cross-space agreement (`clustering_original_vs_pca.csv`).

### Refactors, Optimizations & Debugging (`< 30%`)
- **Experimental design and execution (`20%`, weight `8.0%`)**
  - Refactored, optimized, and debugged grid execution and diagnostics loops in `src/iml_project_v3/experiments/grids.py`, `execution.py`, `runner.py`, and `diagnostics.py` (e.g., optimizing pure-Python K-Means/K-Means++/FCM grid sweeps, verifying `KMEANS_METRICS` and `FCM_STOP_CRITERIA`/`FCM_TOLS` parameter sweeps, and debugging seed propagation and warning/timing capture in `utils/timing.py`).
- **Integration, testing, and delivery (`10%`, weight `5.0%`)**
  - Performed integration debugging, test fixes, and Ruff lint cleanup across `main_v3.py`, `tests/v3/`, and the preprocessing, K-Means, K-Means++, and FCM modules.

### Technical Report & Conclusions (`25%`, weight `8.0%`)
- Wrote and interpreted the sections covering dataset coverage and shared preprocessing (`reports/sections/01_introduction.tex`), K-Means / K-Means++ / FCM methodology (`02_algorithms_implementation.tex`), K-Means++ seeding and FCM $C$/$m$/stopping-rule findings (`03_clustering_results_per_dataset.tex`, `04_clustering_synthesis.tex`), original-vs-PCA clustering comparisons (`05_dimensionality_visualization.tex`), and shared conclusions/review (`06_reproducibility_conclusions.tex`).

---

## Member 2 — Luis David Landicho Antonio (24.3% Weighted Total)

### Initial Coding (`> 50%`)
- **DBSCAN (`100%`, weight `5.0%`)**
  - Implemented `DBSCANClusterer` in `src/iml_project_v3/core/clustering/dbscan.py` and tests in `tests/v3/core/test_dbscan.py`.
  - Built a validated wrapper over `sklearn.cluster.DBSCAN` supporting 23 distance metrics, metric/search-algorithm (`auto`, `ball_tree`, `kd_tree`, `brute`) compatibility checks, label-free `k_distance_curve` for `eps` selection, noise (`-1`) conventions, and `eps`/`min_samples`/search-structure experiments.
- **BIRCH (`100%`, weight `5.0%`)**
  - Implemented `BIRCHClusterer` in `src/iml_project_v3/core/clustering/birch.py` and tests in `tests/v3/core/test_birch.py`.
  - Built a validated wrapper over `sklearn.cluster.Birch` covering `threshold`, `branching_factor`, `n_clusters` (including `None` to inspect raw CF-tree leaf subclusters without agglomerative merging), `compute_labels`, subcluster metadata, and row-order sensitivity.
- **Additional algorithm from scratch — K-Prototypes (`80%`, weight `9.0%`)**
  - Implemented `KPrototypesClusterer` in `src/iml_project_v3/core/clustering/kprototypes.py` and tests in `tests/v3/core/test_kprototypes.py`.
  - Coded Huang's (1997) mixed-data clustering algorithm combining squared Euclidean distance on numeric attributes with $\gamma \times$ categorical Hamming mismatches, mean + mode prototype updates, automatic $\gamma$ estimation from numeric standard deviations, and online allocation/reallocation.

### Co-Owned Initial Development (`50%`)
- **K-Means from scratch (`50%`, weight `9.0%`)**
  - Co-implemented `KMeansClusterer` (`src/iml_project_v3/core/clustering/kmeans.py`, `tests/v3/core/test_kmeans.py`).
  - Owned MacQueen/Forgy distinct-row centroid initialization (preventing duplicate initial centroids on datasets with repeated rows like `cmc`), explicit initial-centroid array validation, `n_init` multi-start selection, the `manhattan` ($L_1$) + per-feature median (K-Medians) extension, and label-free `elbow_curve` K-selection utilities.

### Refactors, Optimizations & Debugging (`< 30%`)
- **Data loading and preprocessing (`10%`, weight `6.0%`)**
  - Refactored and debugged `src/iml_project_v3/utils/preprocessing.py` and `datasets.py` for mixed-data (`X_mixed`) categorical integer-code alignment, `categorical_features` index contracts consumed by `KPrototypesClusterer`, and numeric matrix edge cases affecting DBSCAN/BIRCH distance metrics.

### Technical Report & Conclusions (`25%`, weight `8.0%`)
- Authored DBSCAN, BIRCH, K-Means ($K$/metric selection), and K-Prototypes methodology (`reports/sections/02_algorithms_implementation.tex`), DBSCAN/BIRCH parameter-interaction and search-structure timing analyses plus mixed-data K-Prototypes discussions (`03_clustering_results_per_dataset.tex`, `04_clustering_synthesis.tex`), and shared conclusions/review (`06_reproducibility_conclusions.tex`).

---

## Member 3 — Bhavan Mullur Gopal (22.2% Weighted Total)

### Initial Coding (`> 50%`)
- **Clustering evaluation and interpretation (`100%`, weight `8.0%`)**
  - Implemented `ClusteringEvaluator` (`src/iml_project_v3/experiments/evaluation.py`), `aggregation.py`, `analysis.py`, `report_plots.py`, `utils/statistics.py`, and `utils/labels.py` (with tests in `tests/v3/experiments/test_evaluation.py`, `test_aggregation.py`, `test_analysis.py`, `test_report_plots.py`, and `tests/v3/utils/test_statistics_and_contracts.py`).
  - Implemented external metrics (ARI, purity, pairwise F-measure, confusion matrix) and internal metrics (Silhouette, Davies–Bouldin, Calinski–Harabasz) with explicit noise (`-1`) and `*_no_noise` variants, population-std (`ddof=0`) seed aggregation, label-free `select_best` configuration selection, `mean_pairwise_ari` stability, `analysis_tables` (parameter influence, DBSCAN search-algorithm effect, FCM stopping study, criterion comparison), and `run_scalability`.
- **Experimental design and execution (`80%`, weight `8.0%`)**
  - Implemented `src/iml_project_v3/experiments/grids.py`, `execution.py`, `runner.py`, `diagnostics.py`, and `core/clustering/registry.py` (with tests in `tests/v3/experiments/test_grids.py`, `test_execution.py`, `test_runner.py`, `test_diagnostics.py`, and `tests/v3/core/test_base_and_registry.py`).
  - Designed the hyperparameter grids across `cmc`, `grid`, and `heart-statlog`, the 10-seed evaluation protocol, `--quick` smoke-test grids, 25/50/75/100% scalability sweeps, and the multi-stage diagnostics suite (`dbscan_params`, `dbscan_timing`, `birch_order`, `fcm_m`, `fcm_stop`, `scaling`, etc.).
- **Integration, testing, and delivery (`80%`, weight `5.0%`)**
  - Implemented the unified CLI entry point `main_v3.py` (`cluster`, `pca`, `pca-compare`, `all`, `single`, `diagnostics`), shared architecture contracts (`core/clustering/base.py`, `utils/contracts.py`, `utils/validation.py`, `utils/paths.py`, `utils/timing.py`), `README.md`, `requirements.txt`, test suite structure (`tests/v3/fixtures.py`, `tests/v3/test_main_v3.py`), and submission packaging (`submission.zip`).

### Refactors, Optimizations & Debugging (`< 30%`)
- **Additional algorithm from scratch — K-Prototypes (`20%`, weight `9.0%`)**
  - Refactored, optimized, and debugged `src/iml_project_v3/core/clustering/kprototypes.py` — vectorizing numeric distance computations via `src/iml_project_v3/utils/distances.py` (`squared_euclidean_matrix`), fixing `gamma=None`, empty-cluster, and categorical-mode edge cases, and aligning `ClusterResult` metadata and parameter validation with the experiment registry/runner.

### Technical Report & Conclusions (`25%`, weight `8.0%`)
- Authored the evaluation protocol and experimental setup (`reports/sections/02_algorithms_implementation.tex`), cross-dataset synthesis, internal vs. external criterion disagreement, computational cost/scalability analysis, and limitations/future work (`03_clustering_results_per_dataset.tex`, `04_clustering_synthesis.tex`, `06_reproducibility_conclusions.tex`), plus bibliography/formatting consistency and review.

---

## Member 4 — Vinay Narayanappa (21.9% Weighted Total)

### Initial Coding (`> 50%`)
- **PCA implementation from scratch (`100%`, weight `9.0%`)**
  - Implemented `PCA` (`src/iml_project_v3/core/pca.py`), `BaseEmbedder` (`src/iml_project_v3/core/embedding.py`), `pca_comparison.py` (`src/iml_project_v3/experiments/pca_comparison.py`), and tests (`tests/v3/core/test_pca.py`, `tests/v3/experiments/test_pca_comparison.py`).
  - Coded mean centering, covariance matrix estimation, symmetric eigendecomposition (`numpy.linalg.eigh`), descending eigenvalue/eigenvector sorting, component selection by integer $k$ or explained-variance fraction, `transform`, `inverse_transform`, reconstruction MSE, `format_pca_report` (`pca_report.txt`), and standalone comparisons against `sklearn.decomposition.PCA`, `IncrementalPCA`, and `KernelPCA` (`linear`, `rbf`, `poly`).
- **Isomap / visualization (`100%`, weight `5.0%`)**
  - Implemented `IsomapEmbedder` (`src/iml_project_v3/core/isomap.py`, `tests/v3/core/test_isomap.py`) and `ClusteringVisualizer` (`src/iml_project_v3/utils/visualization.py`, `tests/v3/utils/test_visualization.py`, `tests/v3/utils/test_visualization_extensions.py`).
  - Built headless 300 DPI Matplotlib rendering (without global `pyplot` state), `ISOMAP_NEIGHBORS_SWEEP` (`5, 10, 20, 40`) capturing reconstruction error and disconnected-graph warnings, Step 2 original-data and Step 8 PCA-subspace plots, scree and reconstruction-error curves, PCA vs. Isomap 2D comparative panels (classes, original-space clusters, reduced-space clusters), and consistent grey `"x"` noise styling.

### Co-Owned Initial Development (`50%`)
- **PCA-based clustering analysis (`50%`, weight `6.0%`)**
  - Co-implemented `src/iml_project_v3/experiments/dimensionality.py` (`run_dimensionality_analysis`, `format_pca_report`, `_pca_analysis`, `_isomap_analysis`, `_plot_pca_vs_isomap`, and `tests/v3/experiments/test_dimensionality.py`).
  - Owned the PCA projection/reconstruction pipeline, overall vs. numeric-only reconstruction MSE (`reconstruction_mse_numeric`) and binary-category reconstruction agreement, `summary.json` export, and embedding visualizations of original vs. PCA-reduced clusterings.

### Refactors, Optimizations & Debugging (`< 30%`)
- **Data loading and preprocessing (`10%`, weight `6.0%`)**
  - Refactored and debugged `src/iml_project_v3/utils/preprocessing.py` for numeric matrix `float64` validation, zero-variance/NaN edge cases, and numeric-column index tracking needed by PCA, Isomap, and `reconstruction_mse_numeric` under both `ordinal` and `onehot` encodings.
- **Fuzzy C-Means from scratch (`20%`, weight `9.0%`)**
  - Refactored, optimized, and debugged `src/iml_project_v3/core/clustering/fuzzy_cmeans.py` — vectorizing pairwise distance computations via `src/iml_project_v3/utils/distances.py`, hardening zero-distance singularities ($d_{ij} = 0$) in membership updates, improving numerical stability for high fuzzifier $m$, and debugging convergence tolerances across the three stopping criteria.
- **Integration, testing, and delivery (`10%`, weight `5.0%`)**
  - Debugged `pca` and `pca-compare` CLI integration in `main_v3.py`, headless Matplotlib backend behavior in `tests/v3/`, and dimensionality artifact paths/schemas.

### Technical Report & Conclusions (`25%`, weight `8.0%`)
- Authored `reports/sections/05_dimensionality_visualization.tex` (covariance-matrix PCA diagnostics, PCA vs. Isomap comparative visualizations, and scikit-learn PCA variant comparisons), curated figure panels across all three datasets (`reports/figures/`), and contributed to conclusions, limitations, and final review (`06_reproducibility_conclusions.tex`).

---

## Quick Cross-Reference by Work Package

| Work Package | Initial Coding (`> 50%`) / Co-Owners (`50%`) | Refactors, Optimizations & Debugging (`< 30%`) | Primary Repository Files |
|---|---|---|---|
| Data loading and preprocessing | **Soham** (80%) | **Luis** (10%), **Vinay** (10%) | `utils/arff_reader.py`, `utils/datasets.py`, `utils/preprocessing.py`, `tests/v3/utils/test_arff_reader.py`, `tests/v3/utils/test_preprocessing.py` |
| DBSCAN | **Luis** (100%) | — | `core/clustering/dbscan.py`, `tests/v3/core/test_dbscan.py` |
| BIRCH | **Luis** (100%) | — | `core/clustering/birch.py`, `tests/v3/core/test_birch.py` |
| K-Means from scratch | **Soham** (50%) & **Luis** (50%) | — | `core/clustering/kmeans.py`, `tests/v3/core/test_kmeans.py` |
| Improved K-Means from scratch | **Soham** (100%) | — | `core/clustering/kmeans_plus_plus.py`, `tests/v3/core/test_kmeans_plus_plus.py` |
| Additional algorithm from scratch | **Luis** (80%) | **Bhavan** (20%) | `core/clustering/kprototypes.py`, `utils/distances.py`, `tests/v3/core/test_kprototypes.py` |
| Fuzzy C-Means from scratch | **Soham** (80%) | **Vinay** (20%) | `core/clustering/fuzzy_cmeans.py`, `utils/distances.py`, `tests/v3/core/test_fuzzy_cmeans.py` |
| Experimental design and execution | **Bhavan** (80%) | **Soham** (20%) | `experiments/grids.py`, `experiments/execution.py`, `experiments/runner.py`, `experiments/diagnostics.py`, `core/clustering/registry.py` |
| Clustering evaluation and interpretation | **Bhavan** (100%) | — | `experiments/evaluation.py`, `experiments/aggregation.py`, `experiments/analysis.py`, `experiments/report_plots.py`, `utils/statistics.py`, `utils/labels.py` |
| PCA implementation from scratch | **Vinay** (100%) | — | `core/pca.py`, `core/embedding.py`, `experiments/pca_comparison.py`, `tests/v3/core/test_pca.py`, `tests/v3/experiments/test_pca_comparison.py` |
| PCA-based clustering analysis | **Soham** (50%) & **Vinay** (50%) | — | `experiments/dimensionality.py`, `tests/v3/experiments/test_dimensionality.py` |
| Isomap / visualization | **Vinay** (100%) | — | `core/isomap.py`, `utils/visualization.py`, `tests/v3/core/test_isomap.py`, `tests/v3/utils/test_visualization*.py` |
| Technical report and conclusions | **All four equally** (25% each) | — | `reports/main.tex`, `reports/sections/01_*.tex`–`06_*.tex`, `reports/references.bib`, `reports/figures/` |
| Integration, testing, and delivery | **Bhavan** (80%) | **Soham** (10%), **Vinay** (10%) | `main_v3.py`, `README.md`, `requirements.txt`, `core/clustering/base.py`, `utils/contracts.py`, `utils/validation.py`, `utils/paths.py`, `utils/timing.py`, `tests/v3/` |
