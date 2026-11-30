# IML Work 3: Clustering and Visualization

## Team

- Soham Chakraborty
- Luis David Landicho Antonio
- Bhavan Mullur Gopal
- Vinay Narayanappa

## Environment

- **Python:** 3.11 (tested with 3.11.18), PyCharm project.
- **Operating systems:** macOS (zsh) and Windows 11.
- **Hardware:** any multi-core CPU; no GPU needed.
- **Libraries:** pinned in `requirements.txt` (NumPy, SciPy, pandas, scikit-learn, Matplotlib).

The repository holds two independent packages:

| Package | Work | Entry point | Tests | Documentation |
|---|---|---|---|---|
| `src/iml_project_v3` | Work 3: clustering, PCA, Isomap | `main_v3.py` | `tests/v3` | this file |
| `src/iml_project_v2` | Work 2: lazy/eager classification | `main_v2.py` | `tests/v2` | `README_v2.md` |

`iml_project_v3` does not import anything from `iml_project_v2`.

---

## Installation

Open a terminal in the project folder (where `main_v3.py` and `requirements.txt` are), then:

```bash
python3 -m venv .venv               # Windows: python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All paths below are relative to this folder.

---

## Data sets

| Data set | Folder | Rows | Attributes | Classes | Type |
|---|---|---|---|---|---|
| cmc | `data/cmc` | 1,473 | 2 numeric + 7 nominal (3 ordinal, 3 binary) | 3 | mixed |
| TAO-Grid | `data/grid` | 1,888 | 2 numeric | 2 | numeric |
| Heart-Statlog | `data/heart-statlog` | 270 | 6 numeric + 7 coded categorical | 2 | mixed |

Each data set is read in full, once (Work 3 has no cross-validation). If
`data/<name>/<name>.arff` exists it is used; otherwise the data set is rebuilt
from the ten `*.test.arff` folds of Work 2, whose union is every row exactly
once. Train folds are never read.

The class attribute is removed from the features before clustering and is
used only afterwards, for external metrics (ARI, purity, F-measure, confusion
matrix). Parameter selection never uses it.

### Preprocessing (the same for every algorithm)

Defined in `src/iml_project_v3/utils/preprocessing.py`:

- **Numeric attributes:** median imputation, then min-max scaling to [0, 1].
- **Binary categorical attributes:** a single 0/1 column.
- **Ordinal categorical attributes** (cmc: wife's and husband's education, standard-of-living index): the level rank scaled to [0, 1] with `--encoding ordinal` (default), or one-hot with `--encoding onehot`.
- **Other categorical attributes:** one-hot. Missing categories are imputed with the mode.
- **K-Prototypes** clusters a second view of the same rows: numeric attributes scaled as above, and categorical attributes as category codes (`categorical_indices`).
- Heart-Statlog stores its coded attributes as REAL. `sex`, `chest`, `fasting_blood_sugar`, `resting_electrocardiographic_results`, `exercise_induced_angina`, `slope` and `thal` are declared categorical in `DATASET_SPECS`.

---

## Running

```bash
python main_v3.py all                 # every clustering grid, then the PCA/Isomap analysis
python main_v3.py cluster             # clustering grids only
python main_v3.py pca                 # PCA/Isomap analysis only (uses cluster results if present)
python main_v3.py single --dataset cmc --algorithm kmeans --param n_clusters=3 --param random_state=0
python main_v3.py all --quick --seeds 2   # small grids, for a fast smoke test
```

A full `all` run of all three data sets (7,375 clustering runs, the scalability
runs and the PCA/Isomap analysis) takes about 4 minutes on a laptop; Fuzzy C-Means
(1,440 runs per data set, including the stopping-rule study) takes most of it.

### Options

| Option | Commands | Default | Meaning |
|---|---|---|---|
| `--datasets` | cluster, pca, all | `cmc grid heart-statlog` | Data set folders under `--data-root` (aliases: `tao-grid`, `heart`) |
| `--data-root` | all | `data` | Folder with the data sets |
| `--output-dir` | all | `results` | Output folder. The default creates the next free `results/experiment_results_{N}` (as in Work 2); pass an existing folder to reuse it (e.g. `pca` after `cluster`) |
| `--encoding` | all | `ordinal` | `ordinal` or `onehot` for ordinal categorical attributes |
| `--seeds N` | cluster, pca, all | `10` | Seeded algorithms run with seeds `0..N-1`; mean and std are reported |
| `--algorithms` | cluster, all | all six | Any of `dbscan birch kmeans kmeans++ kprototypes fcm` |
| `--quick` | cluster, all | off | Small grids |
| `--criterion` | cluster, all | `silhouette` | Internal metric used to choose the best configuration: `silhouette`, `davies_bouldin` or `calinski_harabasz` |
| `--max-noise-fraction` | cluster, all | `0.3` | Configurations with more noise (DBSCAN) are not eligible as best |
| `--max-clusters` | cluster, all | `15` | Configurations with more clusters are not eligible as best |
| `--no-plots` | cluster, all | off | Skip the figures |
| `--no-scalability` | cluster, all | off | Skip the run time vs number of observations experiment |
| `--variance` | pca, all | `0.9` | PCA keeps the smallest k reaching this explained variance; a value ≥ 1 is k itself |
| `--isomap-neighbors` | pca, all | `10` | Isomap `n_neighbors` for the figures (a sweep of 5/10/20/40 is also saved) |
| `--algorithm`, `--param` | pca | best found | Clustering algorithm for the reduced data (`kmeans`, `kmeans++`, `kprototypes`) and its parameters |
| `--dataset`, `--algorithm`, `--param key=value` | single | — | Run one configuration; `--param` is repeatable |

### Changing hyperparameters

- **Parameter grids** are constants at the top of `src/iml_project_v3/experiments/grids.py`:
  - `K_RANGE`
  - `DBSCAN_METRICS`, `DBSCAN_MIN_SAMPLES`, `DBSCAN_EPS_QUANTILES`, `DBSCAN_SEARCH_ALGORITHMS`
  - `BIRCH_THRESHOLDS`, `BIRCH_BRANCHING_FACTORS`, `BIRCH_N_CLUSTERS`
  - `KMEANS_METRICS`, `KPROTOTYPES_GAMMAS`
  - `FCM_M_VALUES`, `FCM_INITS`, `FCM_STOP_CRITERION`, `FCM_TOL` (main grid) and `FCM_STOP_CRITERIA`, `FCM_TOLS` (stopping-rule study at m = 2)

  Edit them and rerun `cluster`.
- **DBSCAN `eps`** candidates are quantiles of the k-distance curve (k = `min_samples`), so they adapt to each data set without using labels.
- **Any single configuration** can be run with `single` and `--param`, using the constructor parameters of each class:

| `--algorithm` | Class | Main parameters |
|---|---|---|
| `dbscan` | `core/clustering/dbscan.py: DBSCANClusterer` | `eps`, `min_samples`, `metric`, `algorithm` |
| `birch` | `core/clustering/birch.py: BIRCHClusterer` | `threshold`, `branching_factor`, `n_clusters` |
| `kmeans` | `core/clustering/kmeans.py: KMeansClusterer` | `n_clusters`, `metric` (`sqeuclidean`, `manhattan`), `n_init`, `max_iter`, `random_state` |
| `kmeans++` | `core/clustering/kmeans_plus_plus.py: KMeansPlusPlusClusterer` | same as `kmeans`, without `init` |
| `kprototypes` | `core/clustering/kprototypes.py: KPrototypesClusterer` | `n_clusters`, `gamma` (None = mean numeric std), `n_init`, `max_iter`, `random_state` (`categorical_features` is filled in automatically) |
| `fcm` | `core/clustering/fuzzy_cmeans.py: FuzzyCMeansClusterer` | `n_clusters`, `m`, `init`, `stop_criterion`, `tol`, `max_iter`, `random_state` |

Examples:

```bash
python main_v3.py single --dataset grid --algorithm dbscan --param eps=0.03 --param min_samples=5 --param metric=manhattan --param algorithm=kd_tree
python main_v3.py single --dataset heart-statlog --algorithm fcm --param n_clusters=2 --param m=1.5 --param random_state=3
python main_v3.py pca --datasets cmc --algorithm kprototypes --param n_clusters=3 --param gamma=0.5 --variance 4
```

---

## Outputs

Every run writes into `results/experiment_results_{N}/`, the same folder and
file names as Work 2:

```
results/experiment_results_{N}/
├── all_experiments_results.csv      # every run of every data set: parameters, seed, metrics, time, clusters, noise
├── aggregated_results.csv           # mean and std over seeds per configuration
├── best_configurations.csv          # best configuration per data set and algorithm (internal criterion only)
├── scalability_results.csv          # run time of the best configurations on 25/50/75/100 % of the rows
└── <dataset>/
    ├── clustering/
    │   ├── all_experiments_results.csv, aggregated_results.csv, scalability_results.csv
    │   ├── best_configurations.csv / .json
    │   ├── analysis/
    │   │   ├── parameter_influence.csv              # spread of silhouette/ARI/time over each parameter's values
    │   │   ├── dbscan_search_algorithm_effect.csv   # time per metric and search algorithm; identical partitions?
    │   │   └── fcm_stopping_study.csv               # iterations, time and quality per stopping criterion and tol
    │   └── plots/      # K/C selection (silhouette, DBI, ARI, time), elbow/cost curves, FCM validity indices,
    │                   # DBSCAN k-distance and eps sweeps, BIRCH threshold sweeps, algorithm comparisons,
    │                   # confusion matrices of the best configurations, run time vs n
    ├── dimensionality/
    │   ├── pca_report.txt                     # steps 3-7: mean, covariance, eigenpairs, k, W, transformed rows
    │   ├── step2_original_data.png, step8_pca_subspace.png, pca_scree.png, pca_reconstruction_error.png
    │   ├── clustering_original_vs_pca.csv     # quality, time, stability and agreement, original vs PCA space
    │   ├── isomap_neighbors_sweep.csv
    │   ├── pca_vs_isomap_{classes,clusters_original,clusters_pca}.png
    │   └── summary.json
    └── single/                                # figures of `single` runs
```

The PCA steps (mean, covariance matrix, eigenvalues and eigenvectors before
and after sorting, and the transformed data) are also printed to the console.

---

## Project structure

Layers depend only downwards: `experiments` → `core` → `utils`.

```
src/iml_project_v3/
├── utils/                           # shared infrastructure, no algorithm logic
│   ├── contracts.py                 # ClusterResult, EvaluationResult, noise label (-1)
│   ├── validation.py                # argument / feature-matrix checks used everywhere
│   ├── statistics.py                # NaN-aware mean/std, per-seed curve summaries
│   ├── arff_reader.py               # full data set loading
│   ├── preprocessing.py             # encoding, scaling, imputation, data set specs
│   ├── visualization.py             # Matplotlib figures
│   └── paths.py                     # results/experiment_results_{N}
├── core/                            # algorithms
│   ├── clustering/
│   │   ├── base.py                  # BaseClusterer: fit / fit_predict / get_result / repr
│   │   ├── registry.py              # catalogue: names, classes, seeded, data view, reported metadata
│   │   ├── dbscan.py, birch.py      # scikit-learn wrappers (tasks 2, 3)
│   │   ├── kmeans.py                # own K-Means, pure Python (task 4)
│   │   ├── kmeans_plus_plus.py      # own K-Means++ (task 5)
│   │   ├── kprototypes.py           # own K-Prototypes, NumPy (task 6)
│   │   └── fuzzy_cmeans.py          # own Fuzzy C-Means, NumPy (task 7)
│   ├── pca.py                       # own PCA (section 1.2, task 1)
│   └── isomap.py                    # scikit-learn Isomap wrapper
└── experiments/                     # using the algorithms on the data sets
    ├── grids.py                     # parameter grids (edit here to change hyperparameters)
    ├── evaluation.py                # ARI, purity, F-measure, DBI, silhouette, CH, confusion matrix, stability
    ├── execution.py                 # fit + evaluate one configuration; run a grid
    ├── aggregation.py               # mean/std over seeds; label-free best-configuration selection
    ├── analysis.py                  # parameter influence, DBSCAN search, FCM stopping, scalability
    ├── report_plots.py              # figures of a grid run
    ├── runner.py                    # orchestration and result files
    └── dimensionality.py            # PCA/Isomap analysis and clustering on reduced data
```

`*_HANDOVER.md` files next to the modules record the implementation
decisions behind each algorithm (written before this layout; module paths in
them may be older).

---

## Tests

```bash
python -m unittest discover -s tests -t .        # v2 and v3
python -m unittest discover -s tests/v3 -t .     # Work 3 only
python -m unittest tests.v3.core.test_kprototypes
```
