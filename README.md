# IML Practice: Clustering and Visualization Framework (Work 3)

## Team

- Soham Chakraborty
- Luis David Landicho Antonio
- Bhavan Mullur Gopal
- Vinay Narayanappa

## Environment

- **Python Version:** `3.11.18` (compatible with Python 3.11+)
- **Tested Operating Systems:**
  - macOS (tested in Zsh)
  - The code uses only relative paths and the libraries in `requirements.txt`, so it runs unchanged on Windows 11 (PowerShell or Command Prompt).
- **Hardware Requirements:** Standard multi-core CPU (e.g., Intel/AMD x86_64 or Apple Silicon ARM64). No GPU or specialized accelerator hardware is required.
- **Software Requirements:** Python 3.11+ and the standard `pip` package manager. All external libraries are pinned in `requirements.txt` (NumPy, SciPy, pandas, scikit-learn, Matplotlib).

---

## Project structure

The submission package follows the required organization:

```
<NameSurname...>_w3.zip
├── report.pdf                      # Scientific and technical report (outside code/)
└── code/                           # Root directory containing all executable code
    ├── README.md                   # Operational guide and reproduction manual (this file)
    ├── requirements.txt            # Pinned package dependencies
    ├── main_v3.py                  # Unified command-line entry point
    ├── data/                       # ARFF data sets (the 10 Work 2 test folds of each data set are combined)
    │   ├── cmc/                    # Contraceptive method choice: 1,473 rows, 2 numeric + 7 nominal, 3 classes (mixed)
    │   ├── grid/                   # TAO-Grid: 1,888 rows, 2 numeric, 2 classes (numeric)
    │   └── heart-statlog/          # Heart-Statlog: 270 rows, 6 numeric + 7 coded categorical, 2 classes (mixed)
    ├── results/                    # Auto-created output folder
    │   └── experiment_results_{N}/ # One folder per run (see Outputs)
    ├── src/
    │   └── iml_project_v3/         # Main project package (layers depend only downwards: experiments → core → utils)
    │       ├── core/               # Algorithms
    │       │   ├── clustering/
    │       │   │   ├── base.py         # BaseClusterer: shared fit_predict / get_result / repr / result assembly
    │       │   │   ├── registry.py     # Algorithm catalogue: names, classes, seeding, data view, file names
    │       │   │   ├── dbscan.py       # DBSCANClusterer (scikit-learn wrapper, task 2)
    │       │   │   ├── birch.py        # BIRCHClusterer (scikit-learn wrapper, task 3)
    │       │   │   ├── kmeans.py       # KMeansClusterer (own code, pure Python, task 4)
    │       │   │   ├── kmeans_plus_plus.py # KMeansPlusPlusClusterer (own code, task 5)
    │       │   │   ├── kprototypes.py  # KPrototypesClusterer (own code, NumPy, task 6)
    │       │   │   └── fuzzy_cmeans.py # FuzzyCMeansClusterer (own code, NumPy, task 7)
    │       │   ├── embedding.py    # BaseEmbedder: shared fit / fit_transform / repr of PCA and Isomap
    │       │   ├── pca.py          # PCA (own code, section 1.2 task 1)
    │       │   └── isomap.py       # IsomapEmbedder (scikit-learn wrapper)
    │       ├── experiments/        # Running the algorithms on the data sets
    │       │   ├── grids.py        # Parameter grids of every algorithm
    │       │   ├── evaluation.py   # ClusteringEvaluator: ARI, purity, F-measure, DBI, silhouette, CH, confusion matrix
    │       │   ├── execution.py    # Fit and evaluate one configuration; run a grid; shared run/param helpers
    │       │   ├── aggregation.py  # Mean/std over seeds; label-free best-configuration selection
    │       │   ├── analysis.py     # Parameter influence, DBSCAN search algorithms, FCM stopping rules, criteria agreement, scalability
    │       │   ├── report_plots.py # Figures of a grid run
    │       │   ├── runner.py       # Orchestration of the clustering experiments, result files and single runs
    │       │   ├── dimensionality.py # PCA/Isomap analysis, PCA console report and clustering on the reduced data
    │       │   ├── diagnostics.py  # Diagnostics study of DBSCAN, BIRCH, K-Means and FCM on a finished sweep
    │       │   └── pca_comparison.py # Standalone comparison: own PCA vs sklearn PCA / IncrementalPCA / KernelPCA
    │       └── utils/              # Shared infrastructure (no algorithm logic)
    │           ├── contracts.py    # ClusterResult, EvaluationResult
    │           ├── labels.py       # Label vectors: noise label (-1), validation, cluster counts
    │           ├── validation.py   # Argument and feature-matrix checks used by every module
    │           ├── statistics.py   # NaN-aware mean/std, per-seed summaries, K x seed sweeps
    │           ├── distances.py    # NumPy squared-distance matrix (K-Prototypes, FCM)
    │           ├── timing.py       # Timing a block while recording its warnings
    │           ├── datasets.py     # Data set specs and name aliases
    │           ├── arff_reader.py  # Full data set loading
    │           ├── preprocessing.py# Type inference, encoding, scaling, imputation
    │           ├── visualization.py# ClusteringVisualizer (Matplotlib, headless)
    │           └── paths.py        # results/experiment_results_{N}
    └── tests/v3/                   # Automated unit test suite (350 tests across 27 modules)
        ├── core/                   # Every clusterer, PCA, Isomap, base class and registry
        ├── experiments/            # Grids, execution, aggregation, analysis, evaluation, PCA/Isomap pipeline, runner
        ├── utils/                  # Reader, preprocessing, validation, statistics, labels, distances, timing, paths, plots
        └── test_main_v3.py         # Command-line interface
```

> [!NOTE]
> The repository also contains Work 2 (`main_v2.py`, `src/iml_project_v2/`, `tests/v2/`, documented in `README_v2.md`). The two packages are independent: `iml_project_v3` imports nothing from `iml_project_v2`.

### Class Design and Responsibilities

The codebase follows modular, object-oriented design with single-responsibility modules and explicit public interfaces:

1. **`BaseClusterer` (`src/iml_project_v3/core/clustering/base.py`)**:

   - *Abstract Base Class* shared by the six clusterers.
   - *Public Interface:* `fit(X)` clusters a numeric matrix and stores a `ClusterResult`; `fit_predict(X)` returns `int64` labels (noise = `-1`); `get_result()` returns a deep copy of the `ClusterResult` (`RuntimeError` before `fit`); `get_params()` returns the constructor parameters.
   - *Subclasses:*
     - `DBSCANClusterer` and `BIRCHClusterer`: validated wrappers of `sklearn.cluster.DBSCAN` and `sklearn.cluster.Birch` (23 DBSCAN metrics, metric/search-algorithm compatibility checks, `k_distance_curve` for label-free `eps` selection).
     - `KMeansClusterer`: Lloyd's algorithm in pure Python (no library inside the algorithm), random distinct data points as seeds, squared Euclidean + mean update, and the Manhattan + median extension.
     - `KMeansPlusPlusClusterer`: identical to K-Means except the D² seeding of Arthur & Vassilvitskii (2007), so comparisons isolate the effect of initialization.
     - `KPrototypesClusterer`: Huang (1997) for mixed data: squared Euclidean on numeric attributes + γ × categorical mismatches, means and modes as prototypes, online allocation and reallocation.
     - `FuzzyCMeansClusterer`: Bezdek's original FCM with memberships, three stopping criteria, two random initializations, and the PC/PE/Xie–Beni validity indices.
   - *Catalogue:* `registry.py` records each algorithm's display name, class, whether it uses random seeds, which data view it clusters, and which metadata the result tables report; `build_clusterer(name, params)` instantiates any of them.
2. **`PCA` & `IsomapEmbedder` (`src/iml_project_v3/core/pca.py`, `isomap.py`)**:

   - Both inherit from `BaseEmbedder` (`core/embedding.py`): `fit`, `fit_transform`, `get_params`, `repr`, and fitted attributes that are `None` before (and after a failed) fit.
   - `PCA`: own implementation (steps 1–9 of the assignment): mean vector, covariance matrix, `numpy.linalg.eigh`, sorted eigenpairs, k chosen as an int or as the explained-variance fraction, `transform`, `inverse_transform` and reconstruction error. The console report of steps 3–6 is `format_pca_report` in `experiments/dimensionality.py`.
   - `IsomapEmbedder`: wrapper of `sklearn.manifold.Isomap` that records run time, reconstruction error and disconnected-graph warnings.
3. **`ClusteringEvaluator` (`src/iml_project_v3/experiments/evaluation.py`)**:

   - External metrics (ARI, purity, pairwise F-measure, confusion matrix) and internal metrics (Davies–Bouldin, silhouette, Calinski–Harabasz, each also available on its own: `davies_bouldin_index`, `silhouette_index`, `calinski_harabasz_index`), with explicit noise conventions and `*_no_noise` variants.
   - `aggregate_results` returns mean and population std (`ddof=0`) over runs; `mean_pairwise_ari` measures stability across seeds.
4. **`PreparedDataset` & `prepare_dataset` (`src/iml_project_v3/utils/preprocessing.py`)**:

   - Loads a complete data set, removes the class (kept only for evaluation after clustering) and applies **one preprocessing to every algorithm**: numeric attributes median-imputed and min-max scaled to [0, 1]; binary attributes as one 0/1 column; ordinal attributes as scaled ranks (or one-hot with `--encoding onehot`); other nominal attributes one-hot; categorical attributes mode-imputed.
   - Provides a second view, `X_mixed` (numeric scaled + category codes), for K-Prototypes. Attribute types are not taken blindly from the ARFF header: `REAL`/numeric columns go through `infer_feature_type` (detecting binary 0/1 flags and low-cardinality integer codes such as Heart-Statlog's `sex`, `chest`, `thal`, …), with explicit `DatasetSpec` overrides (e.g. keeping `number_of_major_vessels` numeric as a count).
5. **Experiment pipeline (`src/iml_project_v3/experiments/`)**:

   - `grids.py` defines every parameter grid; `execution.py` fits and evaluates each configuration; `aggregation.py` averages over seeds and selects the best configuration by an internal criterion only (class labels are never used to choose parameters); `analysis.py` and `report_plots.py` produce the analysis tables and figures; `runner.py` orchestrates them and writes the result files; `dimensionality.py` runs the PCA/Isomap study.
6. **`ClusteringVisualizer` (`src/iml_project_v3/utils/visualization.py`)**:

   - Headless Matplotlib figures (no global `pyplot` state): data and cluster scatter plots, algorithm comparisons, parameter curves with ±std bands, PCA vs Isomap panels and confusion-matrix heatmaps. Noise (`-1`) is always drawn as grey "x".
   - Every figure is saved at the same resolution, `ClusteringVisualizer(dpi=300)` by default; `plot_curves` accepts `ylim` to give figures of different data sets the same y-axis.

---

## Installation

Follow these steps to set up the working environment and install dependencies on a clean machine:

### 1. Open a terminal in the code folder

Navigate to the root `code/` directory (where `main_v3.py` and `requirements.txt` reside):

```bash
cd <path-to-submission>/code
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

*(On Windows PowerShell or Command Prompt, use `python -m venv .venv`)*

### 3. Activate the virtual environment

- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```
- **Windows PowerShell:**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Windows Command Prompt (CMD):**
  ```cmd
  .venv\Scripts\activate.bat
  ```

### 4. Install the dependencies listed in requirements.txt

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Run the experiments described in this README while the environment is active.

### 6. Deactivate the environment after the experiments have finished

```bash
deactivate
```

---

## Execution order

- **Independent Experiments:** `cluster`, `pca`, `pca-compare`, `all` and `single` can be executed in **any order**. Output directories and result files are created automatically. `diagnostics` needs a finished `cluster` run (see Experiment 7).
- **Using the clustering results in the PCA study (`pca`):**
  - Without `--algorithm`, `pca` clusters the reduced data with the best of K-Means, K-Means++ and K-Prototypes found by a previous `cluster` run **in the same output folder** (`<output-dir>/<dataset>/clustering/best_configurations.csv`). If none exists, it runs a small label-free K sweep itself.
  - `all` does both steps in one folder. To run them separately, run `cluster` first and pass its folder to `pca`:
    1. Run the clustering grids:
       ```bash
       python main_v3.py cluster
       ```
    2. Run the PCA/Isomap study on the folder created by step 1 (for example `results/experiment_results_1`):
       ```bash
       python main_v3.py pca --output-dir results/experiment_results_1
       ```

---

## Entry points

1. **`main_v3.py` (Primary CLI Entry Point):**
   - **Path:** `main_v3.py`
   - **Purpose:** Parses command-line arguments, loads and preprocesses the data sets, runs the clustering grids, selects the best configurations, runs the scalability and PCA/Isomap analyses, and exports CSV reports and figures. It has six commands:
     - `cluster`: parameter grids of the clustering algorithms;
     - `pca`: PCA (own implementation) and Isomap analysis, and clustering on the reduced data;
     - `pca-compare`: compares own covariance PCA against `sklearn.decomposition.PCA`, `IncrementalPCA`, and `KernelPCA`;
     - `all`: `cluster`, followed by `pca` and `pca-compare`, in the same output folder;
     - `single`: one algorithm with explicit parameters;
     - `diagnostics`: diagnostics study of DBSCAN, BIRCH, K-Means and FCM on a finished `cluster` run.
2. **PCA Variant Comparison Entry Point (`pca-compare`, Session 4 Slide 12):**
   - **Command:** `python main_v3.py pca-compare --output-dir results/experiment_results_1`
   - **Purpose:** Compares the own covariance-matrix PCA against `sklearn.decomposition.PCA`, `IncrementalPCA`, and `KernelPCA` (`linear`, `rbf`, `poly`), exporting `pca_variants_comparison.csv`, `summary.json`, and `pca_variants_2d.png` (also runs automatically at the end of `main_v3.py all`).
3. **Automated Test Suite Entry Point:**
   - **Command:** `python -m unittest discover -s tests/v3 -t .`
   - **Purpose:** Executes 350 automated unit tests verifying the clustering algorithms, PCA, Isomap, evaluation metrics, preprocessing, experiment pipeline, PCA variant comparison, plots and command-line interface.

---

## Parameters

All command-line arguments are introduced with explicit flags after the command (`python main_v3.py <command> [options]`); no positional parameters are required besides the command.

### General Parameters (all commands)

| Parameter          | Type                  | Valid Values                         | Default    | Purpose / Scope |
| :----------------- | :-------------------- | :----------------------------------- | :--------- | :-------------- |
| `--datasets`     | Optional list of strings | `cmc`, `grid`, `heart-statlog` (aliases `tao-grid`, `heart`) | `cmc grid heart-statlog` | Data sets to process (`cluster`, `pca`, `all`). |
| `--data-root`    | Optional string/path  | Existing directory path              | `data`     | Folder containing one sub-folder per data set. |
| `--output-dir`   | Optional string/path  | Any valid directory path             | `results`  | Destination folder. The default creates the next free `results/experiment_results_{N}` (as in Work 2); pass an existing folder to reuse it. |
| `--encoding`     | Optional string       | `ordinal`, `onehot`                  | `ordinal`  | Encoding of ordinal categorical attributes for the numeric algorithms (cmc: 12 columns with `ordinal`, 21 with `onehot`). |
| `--seeds`        | Optional integer      | Integer $N \ge 1$                    | `10`       | Seeded algorithms (K-Means, K-Means++, K-Prototypes, FCM) run with seeds $0, \dots, N-1$; mean and std are reported (`cluster`, `pca`, `all`). |

### Clustering Parameters (`cluster` and `all`)

| Parameter                | Type                     | Valid Values                                                | Default        | Purpose / Scope |
| :----------------------- | :----------------------- | :---------------------------------------------------------- | :------------- | :-------------- |
| `--algorithms`         | Optional list of strings | `dbscan`, `birch`, `kmeans`, `kmeans++`, `kprototypes`, `fcm` | All six        | Algorithms whose grids are run. |
| `--quick`              | Flag                     | —                                                           | Off            | Small grids for a fast smoke test. |
| `--criterion`          | Optional string          | `silhouette`, `davies_bouldin`, `calinski_harabasz`         | `silhouette`   | Internal (label-free) metric used to select each algorithm's best configuration. |
| `--max-noise-fraction` | Optional float           | Float in $[0, 1]$                                           | `0.3`          | Configurations with more noise (DBSCAN) are not eligible as best. |
| `--max-clusters`       | Optional integer         | Integer $\ge 2$                                             | `15`           | Configurations with more clusters (e.g. BIRCH without a global step) are not eligible as best. |
| `--no-plots`           | Flag                     | —                                                           | Off            | Skip the figures. |
| `--no-scalability`     | Flag                     | —                                                           | Off            | Skip the execution time vs number of observations experiment. |

### PCA and Isomap Parameters (`pca` and `all`)

| Parameter              | Type                     | Valid Values                              | Default      | Purpose / Scope |
| :--------------------- | :----------------------- | :---------------------------------------- | :----------- | :-------------- |
| `--variance`         | Optional float           | Float in $(0, 1)$, or integer $k \ge 1$   | `0.9`        | PCA keeps the smallest k reaching this explained variance; a value $\ge 1$ is k itself. |
| `--isomap-neighbors` | Optional integer         | Integer $\ge 1$, smaller than the number of rows | `10`  | Isomap `n_neighbors` for the figures (a sweep over 5/10/20/40 is also saved). |
| `--algorithm`        | Optional string          | `kmeans`, `kmeans++`, `kprototypes`       | Best found   | Clustering algorithm for the original and reduced data (`pca` only). |
| `--param`            | Optional, repeatable     | `key=value`                               | Best found   | Parameters of `--algorithm`, e.g. `--param n_clusters=3` (`pca` only). |

### Single-Run Parameters (`single`)

| Parameter       | Type                 | Valid Values                                                | Default  | Purpose / Scope |
| :-------------- | :------------------- | :---------------------------------------------------------- | :------- | :-------------- |
| `--dataset`   | Required string      | `cmc`, `grid`, `heart-statlog` (or aliases)                 | —        | Data set to cluster. |
| `--algorithm` | Required string      | `dbscan`, `birch`, `kmeans`, `kmeans++`, `kprototypes`, `fcm` | —      | Algorithm to run. |
| `--param`     | Optional, repeatable | `key=value` (values parsed as Python literals; `None` allowed) | Class defaults | Constructor parameter of the algorithm (see the table below). K-Prototypes' `categorical_features` is filled in automatically. |

### Algorithm Parameters (constructor arguments for `--param`)

| Algorithm      | Class (`src/iml_project_v3/core/clustering/`) | Parameters and defaults |
| :------------- | :--------------------------------------------- | :---------------------- |
| `dbscan`     | `dbscan.py: DBSCANClusterer`                   | `eps=0.5`, `min_samples=5`, `metric="euclidean"`, `algorithm="auto"` (`auto`, `ball_tree`, `kd_tree`, `brute`), `leaf_size=30`, `metric_params=None`, `n_jobs=None` |
| `birch`      | `birch.py: BIRCHClusterer`                     | `threshold=0.5`, `branching_factor=50`, `n_clusters=3` (or `None`), `compute_labels=True` |
| `kmeans`     | `kmeans.py: KMeansClusterer`                   | `n_clusters=3`, `init="random"`, `n_init=1`, `max_iter=300`, `metric="sqeuclidean"` (or `manhattan`), `random_state=None` |
| `kmeans++`   | `kmeans_plus_plus.py: KMeansPlusPlusClusterer` | `n_clusters=3`, `n_init=1`, `max_iter=300`, `metric="sqeuclidean"` (or `manhattan`), `random_state=None` |
| `kprototypes`| `kprototypes.py: KPrototypesClusterer`         | `n_clusters=3`, `gamma=None` (mean std of the numeric attributes), `n_init=1`, `max_iter=100`, `random_state=None` |
| `fcm`        | `fuzzy_cmeans.py: FuzzyCMeansClusterer`        | `n_clusters=3`, `m=2.0`, `init="random_memberships"` (or `random_centers`), `max_iter=1000`, `tol=1e-5`, `stop_criterion="centers"` (or `memberships`, `objective`), `random_state=None` |

### Parameter Grids (`src/iml_project_v3/experiments/grids.py`)

The grids run by `cluster` and `all` are constants at the top of `grids.py`; edit them and rerun `cluster` to change the hyperparameters explored.

| Algorithm      | Constants and values |
| :------------- | :------------------- |
| DBSCAN         | `DBSCAN_METRICS = (euclidean, manhattan, cosine)`, `DBSCAN_MIN_SAMPLES = (3, 5, 10, 20)`, `DBSCAN_EPS_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)` of the k-distance curve (k = `min_samples`, label-free), `DBSCAN_SEARCH_ALGORITHMS = (auto, ball_tree, kd_tree, brute)` |
| BIRCH          | `BIRCH_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5)`, `BIRCH_BRANCHING_FACTORS = (10, 25, 50)`, `BIRCH_N_CLUSTERS = (None, 2, 3, 4, 5, 6, 8)` |
| K-Means, K-Means++ | `K_RANGE = 2…10`, `KMEANS_METRICS = (sqeuclidean, manhattan)` |
| K-Prototypes   | `K_RANGE = 2…10`, `KPROTOTYPES_GAMMAS = (None, 0.1, 0.5, 1.0)` |
| Fuzzy C-Means  | `K_RANGE = 2…10`, `FCM_M_VALUES = (1.5, 2.0, 2.5, 3.0)`, `FCM_INITS = (random_memberships, random_centers)`, `FCM_MAX_ITER = 1000`, `FCM_STOP_CRITERION = centers`, `FCM_TOL = 1e-5`; stopping-rule study at m = 2: `FCM_STOP_CRITERIA = (centers, memberships, objective)` × `FCM_TOLS = (1e-3, 1e-5, 1e-7)` |

> [!NOTE]
> **Parameter Safety:** Each command accepts only its own options (e.g. `--variance` with `cluster`, or `--algorithms` with `single`, is rejected by the CLI), and every algorithm validates its parameters on construction with a `TypeError` or `ValueError`.

---

## Running Experiments

Every command below can be copied and executed directly from the root `code/` folder.

### Experiment 1: Complete Work 3 Pipeline (`all`)

- **Entry point:** `main_v3.py`
- **Command:**
  ```bash
  python main_v3.py all
  ```
- **Output:** Runs every clustering grid on cmc, TAO-Grid and Heart-Statlog (7,375 clustering runs, 10 seeds for seeded algorithms), selects the best configuration of each algorithm, runs the scalability experiment, then the PCA/Isomap study. Creates `results/experiment_results_{N}/` with all CSV reports and figures (see Outputs). Takes about 4 minutes on a laptop.

### Experiment 2: Clustering Grids Only (`cluster`)

- **Entry point:** `main_v3.py`
- **Command:**
  ```bash
  python main_v3.py cluster --datasets cmc heart-statlog --algorithms kmeans kmeans++ kprototypes fcm
  ```
- **Output:** Runs the grids of the selected algorithms (tasks 4–7) on the selected data sets, prints each algorithm's best configuration (silhouette, DBI, ARI, purity, time) and writes the clustering tables, analysis tables and figures.

### Experiment 3: DBSCAN and BIRCH with a Different Selection Criterion

- **Entry point:** `main_v3.py`
- **Command:**
  ```bash
  python main_v3.py cluster --algorithms dbscan birch --criterion davies_bouldin --max-noise-fraction 0.2
  ```
- **Output:** Runs the DBSCAN (metric × `min_samples` × `eps` × search algorithm) and BIRCH (threshold × branching factor × `n_clusters`) grids (tasks 2–3), choosing the best configurations by Davies–Bouldin with at most 20 % noise. `analysis/dbscan_search_algorithm_effect.csv` shows that the search algorithm changes only the run time.

### Experiment 4: PCA and Isomap Study (`pca`)

- **Entry point:** `main_v3.py`
- **Command:**
  ```bash
  python main_v3.py pca --datasets cmc --algorithm kprototypes --param n_clusters=3 --param gamma=0.5 --variance 4
  ```
- **Output:** Prints PCA steps 3–7 to the console (mean vector, covariance matrix, unsorted and sorted eigenvalues/eigenvectors, projection matrix, transformed rows), keeps k = 4 components, reports the reconstruction error, clusters the original and the reduced data with K-Prototypes over 10 seeds (quality, time, stability, agreement), and draws the PCA vs Isomap figures.

### Experiment 5: One Configuration (`single`)

- **Entry point:** `main_v3.py`
- **Commands:**
  ```bash
  python main_v3.py single --dataset grid --algorithm dbscan --param eps=0.03 --param min_samples=5 --param metric=manhattan --param algorithm=kd_tree
  python main_v3.py single --dataset heart-statlog --algorithm fcm --param n_clusters=2 --param m=1.5 --param random_state=3
  ```
- **Output:** Fits one configuration, prints every metric, the number of clusters and noise, the execution time and the confusion matrix, and saves a scatter plot of the clusters on the first two principal components under `<output-dir>/<dataset>/single/`.

### Experiment 6: Quick Smoke Test

- **Entry point:** `main_v3.py`
- **Command:**
  ```bash
  python main_v3.py all --quick --seeds 2
  ```
- **Output:** Runs reduced grids with 2 seeds on every data set (well under a minute), producing the same file structure as Experiment 1.

### Experiment 7: Diagnostics Study of DBSCAN, BIRCH, K-Means and FCM (`diagnostics`)

- **Entry point:** `main_v3.py` (code in `src/iml_project_v3/experiments/diagnostics.py`)
- **Commands:**
  ```bash
  python main_v3.py diagnostics --sweep-dir results/experiment_results_4
  python main_v3.py diagnostics --sweep-dir results/experiment_results_4 --stages fcm_m fcm_stop
  ```
- **Requires:** a finished `cluster` (or `all`) run in `--sweep-dir`; it reads its `aggregated_results.csv` files.
- **Output:** Writes CSVs to `<sweep-dir>/diagnostics/` and figures to `<sweep-dir>/diagnostics/plots/` (about 5–15 minutes for all stages). Stages: `dbscan_params` (eps/minPts vs clusters, noise, Silhouette; best per metric; noise-cap sensitivity), `dbscan_minpts2d` (minPts = 2d), `dbscan_timing` (search structures, 7 repeated timings), `dbscan_structure` (cluster sizes, cosine sectors on TAO-Grid), `distance_contrast`, `birch_params` (threshold x n_clusters, branching factor), `birch_rerun` (BIRCH at threshold 0.05, K = 2 on TAO-Grid, rerun and compared with the main sweep), `birch_order` (row-order permutations), `kmeans_k` (Silhouette and SSE vs K), `kmeans_metric` (Manhattan-scored Silhouette, median centroids), `fcm_m` (m in {1.1, ..., 3.0}, effective clusters, fuzziness), `fcm_m_agreement` (ARI between the crisp partition at each m and at m = 1.5), `fcm_stop` (stopping rules vs a 1e-10 reference), `fcm_final` (selected configurations with max_iter = 1000), `scaling` (time vs n, d and K, per iteration), and `scaling_plot` (redraws the scaling figure from `scaling.csv` without re-timing; only runs when named in `--stages`). Timing stages give slightly different numbers on every run.

---

## Outputs

Each execution automatically writes versioned CSV and PNG artifacts into `results/experiment_results_{N}/` (or the folder passed via `--output-dir`), using the same folder convention and file names as Work 2. Pre-creating the output directory is not required.

### Generated Files and Structure

| Output Artifact | Expected Location | Description and Contents |
| :-------------- | :---------------- | :----------------------- |
| `all_experiments_results.csv` | `results/experiment_results_{N}/` and `<dataset>/clustering/` | One row per algorithm, configuration and seed: parameters, ARI, purity, F-measure, DBI, silhouette, Calinski–Harabasz, number of clusters, noise, execution time and algorithm-specific values (SSE, cost, FCM validity indices). |
| `aggregated_results.csv` | `results/experiment_results_{N}/` and `<dataset>/clustering/` | Mean and population std (`ddof=0`) over seeds for each configuration. |
| `best_configurations.csv` / `.json` | `results/experiment_results_{N}/` and `<dataset>/clustering/` | Best configuration of each algorithm per data set, chosen by the internal criterion only (exact ties broken by configuration name). |
| `scalability_results.csv` | `results/experiment_results_{N}/` and `<dataset>/clustering/` | Execution time of each best configuration on 25/50/75/100 % of the rows. |
| `analysis/parameter_influence.csv` | `<dataset>/clustering/` | Spread of silhouette, ARI and time over each parameter's values. |
| `analysis/dbscan_search_algorithm_effect.csv` | `<dataset>/clustering/` | Time per DBSCAN metric and search algorithm, and whether the partitions are identical. |
| `analysis/fcm_stopping_study.csv` | `<dataset>/clustering/` | Iterations, time, objective and quality per FCM stopping criterion and tolerance. |
| `analysis/criterion_comparison.csv` | `<dataset>/clustering/` | Best configuration chosen by silhouette, Davies–Bouldin and Calinski–Harabasz, per algorithm and overall, and whether the criteria agree. |
| `plots/*.png` | `<dataset>/clustering/` | K/C selection curves (silhouette, DBI, ARI, time), elbow/cost curves, FCM validity indices, DBSCAN k-distance and eps sweeps, BIRCH threshold sweeps, algorithm comparisons, confusion matrices of the best configurations, run time vs number of observations. |
| `pca_report.txt` | `<dataset>/dimensionality/` | PCA steps 3–7: mean vector, covariance matrix, eigenvalues and eigenvectors (unsorted and sorted), chosen k, projection matrix, first transformed rows. |
| `clustering_original_vs_pca.csv` | `<dataset>/dimensionality/` | Clustering quality, execution time, stability across seeds and agreement, original vs PCA-reduced data. |
| `isomap_neighbors_sweep.csv` | `<dataset>/dimensionality/` | Isomap reconstruction error, time and warnings for 5/10/20/40 neighbours. |
| `*.png`, `summary.json` | `<dataset>/dimensionality/` | Original data (step 2), PCA subspace (step 8), scree and reconstruction-error plots, PCA vs Isomap panels (classes, clusters on original data, clusters on reduced data), and a JSON summary of the study (including the reconstruction MSE overall and on the numeric attributes only, `reconstruction_mse_numeric`). |
| `single/*.png` | `<dataset>/single/` | Figures of `single` runs. |

### Console Output

In addition to the exported files, each run prints directly to standard output:

- **Output Folder:** the `results/experiment_results_{N}` folder created for the run.
- **Data Set Summary:** rows, numeric and categorical attributes, classes, encoded columns and imputed values.
- **Progress & Timing:** number of configurations × seeds and run time per algorithm.
- **Best Configurations:** for each algorithm, the selected configuration with its mean number of clusters, silhouette, Davies–Bouldin, ARI, purity and execution time.
- **PCA Report:** mean vector, covariance matrix, eigenvalues and eigenvectors before and after sorting, chosen k, projection matrix, original and transformed rows, and the reconstruction error.
- **Original vs Reduced Clustering:** silhouette, ARI, execution time, stability and agreement for the original and PCA-reduced data.

---

## Running Unit Tests

The project includes an automated test suite with 350 Work 3 unit tests verifying the clustering algorithms (hand-calculated updates, monotone objectives, seeding probabilities), PCA (against scikit-learn), Isomap, evaluation metrics, preprocessing, the experiment pipeline, plots and the command-line interface.

To run all Work 3 unit tests from the root `code/` folder:

```bash
python -m unittest discover -s tests/v3 -t .
```

To run a specific test suite (e.g., K-Prototypes tests):

```bash
python -m unittest tests.v3.core.test_kprototypes
```

To verify code quality and style using Ruff:

```bash
ruff check src/iml_project_v3 tests/v3 main_v3.py
```
