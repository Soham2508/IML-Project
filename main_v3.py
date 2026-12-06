"""Work 3 entry point: clustering and visualization (package ``iml_project_v3``).

Commands (run from the project root; all paths are relative to it):

    python main_v3.py cluster   # parameter grids of all algorithms on all data sets
    python main_v3.py pca       # PCA (own) + Isomap analysis and clustering on reduced data
    python main_v3.py pca-compare  # own PCA vs sklearn PCA / IncrementalPCA / KernelPCA
    python main_v3.py all       # cluster, then pca and pca-compare using the best configurations found
    python main_v3.py single --dataset cmc --algorithm kmeans --param n_clusters=3 --param random_state=0
    python main_v3.py diagnostics --sweep-dir results/experiment_results_4   # diagnostics study of a sweep

See README.md for every option and where to change the parameter grids.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iml_project_v3.core.clustering.registry import ALGORITHMS
from iml_project_v3.experiments.aggregation import CRITERIA
from iml_project_v3.experiments.diagnostics import STAGES as DIAGNOSTICS_STAGES
from iml_project_v3.experiments.diagnostics import run_diagnostics
from iml_project_v3.experiments.dimensionality import (
    ELIGIBLE_ALGORITHMS,
    run_dimensionality_analysis,
)
from iml_project_v3.experiments.pca_comparison import (
    DEFAULT_KERNELS,
    run_pca_comparison,
)
from iml_project_v3.experiments.runner import (
    load_best_configurations,
    run_clustering_experiments,
    run_single_experiment,
)
from iml_project_v3.utils.paths import get_next_experiment_dir
from iml_project_v3.utils.preprocessing import DATASET_SPECS, VALID_ENCODINGS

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


def _add_common_args(parser: argparse.ArgumentParser, many_datasets: bool = True) -> None:
    if many_datasets:
        parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS),
                            help="data set folders under --data-root (default: %(default)s)")
    parser.add_argument("--data-root", default="data", help="folder with the data sets (default: data)")
    parser.add_argument("--output-dir", default="results",
                        help="output folder; the default creates results/experiment_results_{N} "
                             "(the next free N, as in Work 2)")
    parser.add_argument("--encoding", choices=VALID_ENCODINGS, default="ordinal",
                        help="categorical encoding for numeric algorithms (default: %(default)s)")


def _parse_seeds(n: int) -> list[int]:
    if n < 1:
        raise SystemExit("--seeds must be >= 1")
    return list(range(n))


def _parse_variance(value: float) -> float | int:
    return int(value) if value >= 1 else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Work 3: clustering and visualization.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    cluster = subparsers.add_parser("cluster", help="run the parameter grids (grids.py) of the algorithms")
    pca = subparsers.add_parser("pca", help="PCA/Isomap analysis and clustering on the reduced data")
    pca_compare = subparsers.add_parser(
        "pca-compare", help="compare own covariance PCA against sklearn PCA, IncrementalPCA, and KernelPCA"
    )
    everything = subparsers.add_parser("all", help="cluster, then pca and pca-compare with the best configurations")
    for subparser in (cluster, pca, pca_compare, everything):
        _add_common_args(subparser)
    for subparser in (cluster, pca, everything):
        subparser.add_argument("--seeds", type=int, default=10,
                               help="random seeds 0..N-1 for seeded algorithms (default: %(default)s)")
    for subparser in (cluster, everything):
        subparser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
        subparser.add_argument("--quick", action="store_true", help="small grids (smoke test)")
        subparser.add_argument("--criterion", choices=sorted(CRITERIA), default="silhouette",
                               help="internal metric used to pick the best configuration "
                                    "(default: %(default)s)")
        subparser.add_argument("--max-noise-fraction", type=float, default=0.3)
        subparser.add_argument("--max-clusters", type=int, default=15)
        subparser.add_argument("--no-plots", action="store_true")
        subparser.add_argument("--no-scalability", action="store_true",
                               help="skip the run-time vs number-of-observations experiment")
    for subparser in (pca, pca_compare, everything):
        subparser.add_argument("--variance", type=float, default=0.9,
                               help="PCA keeps the smallest k reaching this explained variance; "
                                    "a value >= 1 is read as k itself (default: %(default)s)")
    for subparser in (pca, everything):
        subparser.add_argument("--isomap-neighbors", type=int, default=10)
    pca.add_argument("--criterion", choices=sorted(CRITERIA), default=None,
                     help="internal metric used to pick the best configuration (default: read from "
                          "best_configurations.csv if present, else silhouette)")
    pca.add_argument("--algorithm", choices=ELIGIBLE_ALGORITHMS, default=None,
                     help="clustering algorithm for the reduced data (default: best found in "
                          "<output-dir>/<dataset>/clustering/best_configurations.csv, else a K sweep)")
    pca.add_argument("--param", action="append", type=_parse_param, default=[],
                     help="parameter of --algorithm, e.g. --param n_clusters=3")
    pca_compare.add_argument("--batch-size", type=int, default=None,
                             help="batch size for IncrementalPCA (default: automatic)")
    pca_compare.add_argument("--kernels", nargs="+", default=list(DEFAULT_KERNELS),
                             help="KernelPCA kernels to compare (default: %(default)s)")
    pca_compare.add_argument("--no-plots", action="store_true")
    # ``all`` always uses the best configurations of its own clustering step and default comparison settings.
    everything.set_defaults(algorithm=None, param=[], batch_size=None, kernels=list(DEFAULT_KERNELS))

    single = subparsers.add_parser("single", help="run one algorithm with explicit parameters")
    _add_common_args(single, many_datasets=False)
    single.add_argument("--dataset", required=True)
    single.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    single.add_argument("--param", action="append", type=_parse_param, default=[],
                        help="constructor parameter, repeatable, e.g. --param eps=0.3 --param metric=cosine")

    diagnostics = subparsers.add_parser(
        "diagnostics", help="diagnostics study of DBSCAN, BIRCH, K-Means and FCM on a finished sweep")
    diagnostics.add_argument("--sweep-dir", required=True,
                             help="folder of a finished 'cluster' run, e.g. results/experiment_results_4; "
                                  "outputs go to <sweep-dir>/diagnostics/")
    diagnostics.add_argument("--data-root", default="data", help="folder with the data sets (default: data)")
    diagnostics.add_argument("--stages", nargs="+", choices=list(DIAGNOSTICS_STAGES), default=None,
                             help="subset of stages to run (default: all)")
    return parser


def run_pca(args: argparse.Namespace) -> None:
    params = dict(args.param) or None
    for dataset in args.datasets:
        run_dimensionality_analysis(
            dataset,
            output_dir=args.output_dir,
            data_root=args.data_root,
            encoding=args.encoding,
            variance=_parse_variance(args.variance),
            algorithm=args.algorithm,
            params=params,
            best_configs=None
            if args.algorithm
            else load_best_configurations(args.output_dir, dataset, args.data_root),
            seeds=_parse_seeds(args.seeds),
            isomap_neighbors=args.isomap_neighbors,
            criterion=args.criterion,
        )


def run_pca_compare(args: argparse.Namespace) -> None:
    run_pca_comparison(
        datasets=args.datasets,
        output_dir=args.output_dir,
        data_root=args.data_root,
        encoding=args.encoding,
        variance=_parse_variance(args.variance),
        batch_size=args.batch_size,
        kernels=args.kernels,
        plots=not args.no_plots,
    )


def run_cluster(args: argparse.Namespace) -> None:
    run_clustering_experiments(
        args.datasets,
        algorithms=args.algorithms,
        seeds=_parse_seeds(args.seeds),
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
    run_single_experiment(
        args.dataset,
        args.algorithm,
        dict(args.param),
        output_dir=args.output_dir,
        data_root=args.data_root,
        encoding=args.encoding,
    )


def run_diagnostics_command(args: argparse.Namespace) -> None:
    out = run_diagnostics(args.sweep_dir, data_root=args.data_root, stages=args.stages)
    print(f"Diagnostics outputs: {out}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if getattr(args, "output_dir", None) == "results":
        args.output_dir = str(get_next_experiment_dir("results"))
        print(f"Output folder: {args.output_dir}")
    commands = {
        "cluster": (run_cluster,),
        "pca": (run_pca,),
        "pca-compare": (run_pca_compare,),
        "all": (run_cluster, run_pca, run_pca_compare),
        "single": (run_one,),
        "diagnostics": (run_diagnostics_command,),
    }
    for command in commands[args.command]:
        command(args)


if __name__ == "__main__":
    main()
