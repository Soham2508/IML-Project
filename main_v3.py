"""Work 3 entry point: clustering and visualization (package ``iml_project_v3``).

Commands (run from the project root; all paths are relative to it):

    python main_v3.py cluster   # parameter grids of all algorithms on all data sets
    python main_v3.py pca       # PCA (own) + Isomap analysis and clustering on reduced data
    python main_v3.py all       # cluster, then pca using the best configurations found
    python main_v3.py single --dataset cmc --algorithm kmeans --param n_clusters=3 --param random_state=0

See README.md for every option and where to change the parameter grids.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iml_project_v3.experiments.dimensionality import (
    ELIGIBLE_ALGORITHMS,
    run_dimensionality_analysis,
)
from iml_project_v3.experiments.grids import ALGORITHMS
from iml_project_v3.experiments.runner import (
    CRITERIA,
    DISPLAY_NAMES,
    get_next_experiment_dir,
    run_clustering_experiments,
    run_single,
)
from iml_project_v3.utils.preprocessing import (
    DATASET_SPECS,
    VALID_ENCODINGS,
    prepare_dataset,
)
from iml_project_v3.utils.visualization import ClusteringVisualizer

DEFAULT_DATASETS = tuple(DATASET_SPECS)


def _parse_param(text: str) -> tuple[str, object]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"--param must look like key=value, got {text!r}")
    key, raw = text.split("=", 1)
    if raw in ("None", "null"):
        return key, None
    try:
        return key, ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return key, raw


def _common(parser: argparse.ArgumentParser, many_datasets: bool = True) -> None:
    if many_datasets:
        parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS),
                            help="data set folders under --data-root (default: %(default)s)")
    parser.add_argument("--data-root", default="data", help="folder with the data sets (default: data)")
    parser.add_argument("--output-dir", default="results",
                        help="output folder; the default creates results/experiment_results_{N} "
                             "(the next free N, as in Work 2)")
    parser.add_argument("--encoding", choices=VALID_ENCODINGS, default="ordinal",
                        help="categorical encoding for numeric algorithms (default: %(default)s)")


def _seeds(n: int) -> list[int]:
    if n < 1:
        raise SystemExit("--seeds must be >= 1")
    return list(range(n))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Work 3: clustering and visualization.")
    sub = parser.add_subparsers(dest="command", required=True)

    cluster = sub.add_parser("cluster", help="run the parameter grids (grids.py) of the algorithms")
    pca = sub.add_parser("pca", help="PCA/Isomap analysis and clustering on the reduced data")
    everything = sub.add_parser("all", help="cluster, then pca with the best configurations")
    for p in (cluster, pca, everything):
        _common(p)
        p.add_argument("--seeds", type=int, default=10,
                       help="random seeds 0..N-1 for seeded algorithms (default: %(default)s)")
    for p in (cluster, everything):
        p.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
        p.add_argument("--quick", action="store_true", help="small grids (smoke test)")
        p.add_argument("--criterion", choices=sorted(CRITERIA), default="silhouette",
                       help="internal metric used to pick the best configuration (default: %(default)s)")
        p.add_argument("--max-noise-fraction", type=float, default=0.3)
        p.add_argument("--max-clusters", type=int, default=15)
        p.add_argument("--no-plots", action="store_true")
        p.add_argument("--no-scalability", action="store_true",
                       help="skip the run-time vs number-of-observations experiment")
    for p in (pca, everything):
        p.add_argument("--variance", type=float, default=0.9,
                       help="PCA keeps the smallest k reaching this explained variance; "
                            "a value >= 1 is read as k itself (default: %(default)s)")
        p.add_argument("--isomap-neighbors", type=int, default=10)
    pca.add_argument("--algorithm", choices=ELIGIBLE_ALGORITHMS, default=None,
                     help="clustering algorithm for the reduced data (default: best found in "
                          "<output-dir>/<dataset>/clustering/best_configurations.csv, else a K sweep)")
    pca.add_argument("--param", action="append", type=_parse_param, default=[],
                     help="parameter of --algorithm, e.g. --param n_clusters=3")

    single = sub.add_parser("single", help="run one algorithm with explicit parameters")
    _common(single, many_datasets=False)
    single.add_argument("--dataset", required=True)
    single.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    single.add_argument("--param", action="append", type=_parse_param, default=[],
                        help="constructor parameter, repeatable, e.g. --param eps=0.3 --param metric=cosine")
    return parser


def _variance(value: float) -> float | int:
    return int(value) if value >= 1 else value


def _best_configs(output_dir: str, dataset: str, data_root: str):
    import pandas as pd

    from iml_project_v3.utils.arff_reader import resolve_dataset_dir

    _, name = resolve_dataset_dir(dataset, data_root)
    path = Path(output_dir) / name / "clustering" / "best_configurations.csv"
    return pd.read_csv(path) if path.is_file() else None


def run_pca(args: argparse.Namespace) -> None:
    params = dict(getattr(args, "param", []) or []) or None
    for dataset in args.datasets:
        run_dimensionality_analysis(
            dataset,
            output_dir=args.output_dir,
            data_root=args.data_root,
            encoding=args.encoding,
            variance=_variance(args.variance),
            algorithm=getattr(args, "algorithm", None),
            params=params,
            best_configs=None if getattr(args, "algorithm", None) else _best_configs(
                args.output_dir, dataset, args.data_root),
            seeds=_seeds(args.seeds),
            isomap_neighbors=args.isomap_neighbors,
        )


def run_cluster(args: argparse.Namespace) -> None:
    run_clustering_experiments(
        args.datasets,
        algorithms=args.algorithms,
        seeds=_seeds(args.seeds),
        output_dir=args.output_dir,
        data_root=args.data_root,
        encoding=args.encoding,
        quick=args.quick,
        criterion=args.criterion,
        max_noise_fraction=args.max_noise_fraction,
        max_clusters=args.max_clusters,
        plots=not args.no_plots,
        scalability=not args.no_scalability,
    )


def run_one(args: argparse.Namespace) -> None:
    dataset = prepare_dataset(args.dataset, args.data_root, args.encoding)
    params = dict(args.param)
    if args.algorithm == "kprototypes":
        params.setdefault("categorical_features", dataset.categorical_indices)
    print(dataset.summary())
    row, result, evaluation = run_single(dataset, args.algorithm, params)
    print(f"{DISPLAY_NAMES[args.algorithm]} {params}")
    for key, value in row.items():
        if not key.startswith("param_") and key not in ("dataset", "algorithm", "config_id"):
            print(f"  {key:>24s}: {value}")
    matrix = evaluation.metadata.get("confusion_matrix")
    if matrix is not None:
        print("  confusion matrix (rows = classes, columns = clusters):")
        print(json.dumps(matrix))
    out_dir = Path(args.output_dir) / dataset.name / "single"
    viz = ClusteringVisualizer()
    from iml_project_v3.core.pca import PCA

    embedding = PCA(2).fit_transform(dataset.X) if dataset.X.shape[1] >= 2 else dataset.X
    tag = f"{args.algorithm.replace('+', 'p')}_" + "_".join(f"{k}-{v}" for k, v in sorted(args.param))
    if embedding.shape[1] == 2:
        path = viz.plot_clusters(
            embedding, result.labels, f"{dataset.name}: {DISPLAY_NAMES[args.algorithm]} {dict(args.param)}",
            out_dir / f"{tag or 'default'}.png", x_label="PC1", y_label="PC2",
        )
        print(f"  plot: {path}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.output_dir == "results":
        args.output_dir = str(get_next_experiment_dir("results"))
        print(f"Output folder: {args.output_dir}")
    if args.command == "cluster":
        run_cluster(args)
    elif args.command == "pca":
        run_pca(args)
    elif args.command == "all":
        run_cluster(args)
        run_pca(args)
    else:
        run_one(args)


if __name__ == "__main__":
    main()
