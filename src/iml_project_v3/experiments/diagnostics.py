"""Diagnostics study for DBSCAN, BIRCH, K-Means and Fuzzy C-Means on top of a finished sweep.

Checks what the main parameter grids cannot settle: DBSCAN eps/minPts/metric effects and
minPts = 2d, BIRCH threshold x n_clusters and row-order sensitivity, K-Means choice of K
and Manhattan-scored Silhouette, FCM with m in {1.1, 1.25} and max_iter = 1000, stopping
rules against a tight reference, and repeated timings vs n, d and K.

Run from the project root (``--sweep-dir`` must hold a finished ``cluster`` run):

    python main_v3.py diagnostics --sweep-dir results/experiment_results_4
    python main_v3.py diagnostics --sweep-dir results/experiment_results_4 --stages fcm_m fcm_stop

CSVs go to ``<sweep-dir>/diagnostics/`` and figures to ``<sweep-dir>/diagnostics/plots/``.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score

from iml_project_v3.core.clustering.birch import BIRCHClusterer
from iml_project_v3.core.clustering.dbscan import (
    DBSCANClusterer,
    compatible_algorithms,
    k_distance_curve,
)
from iml_project_v3.core.clustering.fuzzy_cmeans import FuzzyCMeansClusterer
from iml_project_v3.core.clustering.kmeans import KMeansClusterer
from iml_project_v3.experiments.evaluation import ClusteringEvaluator
from iml_project_v3.experiments.execution import config_params
from iml_project_v3.utils.preprocessing import prepare_dataset

SWEEP = Path("results/experiment_results_4")
OUT = SWEEP / "diagnostics"
FIG = OUT / "plots"
DATA_ROOT = "data"
DATASETS = ("cmc", "grid", "heart-statlog")
LABEL = {"cmc": "cmc", "grid": "TAO-Grid", "heart-statlog": "Heart-Statlog"}
SEEDS = tuple(range(10))
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
MAX_ITER = 1000

RC_PARAMS = {
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 9.5,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.3,
}
COLORS = ["#2a6fb0", "#e07b22", "#3a9a4f", "#c23b3b", "#7b52ab", "#8c6d31"]

_DATA: dict[tuple[str, str], object] = {}
EVAL = ClusteringEvaluator()


_DEFAULT_DBSCAN_PICKS: dict[str, dict[str, Any]] = {
    "cmc": {"eps": 0.412166, "min_samples": 20, "metric": "euclidean"},
    "heart-statlog": {"eps": 1.496132, "min_samples": 3, "metric": "euclidean"},
    "grid": {"eps": 2.7e-05, "min_samples": 10, "metric": "cosine"},
}
_DEFAULT_BIRCH_PICKS: dict[str, dict[str, Any]] = {
    "cmc": {"threshold": 0.2, "branching_factor": 10, "n_clusters": 4},
    "grid": {"threshold": 0.3, "branching_factor": 10, "n_clusters": 3},
    "heart-statlog": {"threshold": 0.2, "branching_factor": 10, "n_clusters": 8},
}
_DEFAULT_K_PICKS: dict[str, int] = {"cmc": 3, "grid": 3, "heart-statlog": 2}


def _new_figure(figsize: tuple[float, float]) -> Figure:
    fig = Figure(figsize=figsize, dpi=RC_PARAMS["figure.dpi"])
    FigureCanvasAgg(fig)
    return fig


def _load_best_config(ds: str, algorithm: str) -> dict[str, Any] | None:
    """Load best parameters for ``algorithm`` on ``ds`` from ``SWEEP``, or ``None``."""
    path = SWEEP / ds / "clustering" / "best_configurations.csv"
    if not path.is_file():
        return None
    best_df = pd.read_csv(path)
    if "algorithm" not in best_df.columns or "config_id" not in best_df.columns:
        return None
    rows = best_df[best_df["algorithm"] == algorithm]
    if rows.empty:
        return None
    return config_params(str(rows.iloc[0]["config_id"]))


def data(name: str):
    key = (DATA_ROOT, name)
    if key not in _DATA:
        _DATA[key] = prepare_dataset(name, DATA_ROOT, "ordinal")
    return _DATA[key]


def sweep(name: str) -> pd.DataFrame:
    return pd.read_csv(SWEEP / name / "clustering" / "aggregated_results.csv")


def save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    return df


def savefig(fig: Figure, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.clear()


def eps_candidates(X, ms, metric):
    dist = k_distance_curve(X, min(ms, X.shape[0]), metric=metric)
    return [e for e in sorted({round(float(v), 6) for v in np.quantile(dist, QUANTILES)}) if e > 0]


def _pop_std(values: pd.Series) -> float:
    """Population standard deviation (ddof=0), as in the rest of iml_project_v3."""
    return float(values.std(ddof=0))


def eligible(k, noise, cap=0.30):
    return (k >= 2) & (k <= 15) & (noise <= cap)


# ---------------------------------------------------------------- DBSCAN


def stage_dbscan_params() -> None:
    """eps/min_samples vs clusters, noise, Silhouette; best per metric; noise-cap sensitivity."""
    fig = _new_figure((10.5, 7.4))
    axes = fig.subplots(3, 3)
    best_rows, cap_rows = [], []
    for r, ds in enumerate(DATASETS):
        a = sweep(ds)
        d = a[(a.algorithm == "dbscan") & (a.param_algorithm == "auto")].copy()
        d["elig"] = eligible(d.n_clusters_mean, d.noise_fraction_mean)
        e = d[d.param_metric == "euclidean"]
        for i, ms in enumerate(sorted(e.param_min_samples.unique())):
            g = e[e.param_min_samples == ms].sort_values("param_eps")
            for c, col in enumerate(["n_clusters_mean", "noise_fraction_mean", "silhouette_mean"]):
                y = g[col] * (100 if col == "noise_fraction_mean" else 1)
                ax = axes[r, c]
                ax.plot(g.param_eps, y, "-", color=COLORS[i], lw=1.3, label=f"minPts={int(ms)}")
                ax.scatter(g.param_eps[g.elig], y[g.elig], color=COLORS[i], s=26, zorder=3)
                ax.scatter(g.param_eps[~g.elig], y[~g.elig], facecolor="white",
                           edgecolor=COLORS[i], s=22, zorder=3)
        if ds == "grid":
            axes[r, 0].set_yticks([0, 1])
            axes[r, 0].set_ylim(-0.2, 1.4)
            axes[r, 2].text(0.5, 0.5, "undefined: every Euclidean\nconfiguration gives 0 or 1 cluster",
                            ha="center", va="center", transform=axes[r, 2].transAxes)
            axes[r, 2].set_xticks([])
            axes[r, 2].set_yticks([])
        else:
            axes[r, 0].set_yscale("log")
        axes[r, 0].set_ylabel(f"{LABEL[ds]}\nnumber of clusters")
        axes[r, 1].set_ylabel("noise (%)")
        axes[r, 1].axhline(30, color="gray", ls="--", lw=1)
        axes[r, 2].set_ylabel("Silhouette (non-noise)")
        for c in range(3):
            axes[r, c].set_xlabel(r"$\varepsilon$ (Euclidean)")
        for metric in ("euclidean", "manhattan", "cosine"):
            m = d[(d.param_metric == metric) & d.elig]
            row = {"dataset": ds, "metric": metric, "n_configs": int((d.param_metric == metric).sum()),
                   "n_eligible": len(m)}
            if len(m):
                b = m.sort_values(["silhouette_mean", "param_eps"], ascending=[False, True]).iloc[0]
                row.update(eps=b.param_eps, min_samples=int(b.param_min_samples),
                           k=int(b.n_clusters_mean), noise=b.noise_fraction_mean,
                           silhouette=b.silhouette_mean, ari=b.ari_mean,
                           ari_no_noise=b.ari_no_noise_mean)
            best_rows.append(row)
        for cap in (0.1, 0.2, 0.3, 0.4, 0.5):
            m = d[eligible(d.n_clusters_mean, d.noise_fraction_mean, cap)]
            if len(m):
                b = m.sort_values("silhouette_mean", ascending=False).iloc[0]
                cap_rows.append({"dataset": ds, "cap": cap, "metric": b.param_metric,
                                 "eps": b.param_eps, "min_samples": int(b.param_min_samples),
                                 "k": int(b.n_clusters_mean), "noise": b.noise_fraction_mean,
                                 "silhouette": b.silhouette_mean, "ari": b.ari_mean})
            else:
                cap_rows.append({"dataset": ds, "cap": cap})
    axes[0, 0].legend(loc="upper right")
    fig.tight_layout()
    savefig(fig, "dbscan_params")
    print(save(pd.DataFrame(best_rows), "dbscan_best_per_metric").round(4).to_string())
    print(save(pd.DataFrame(cap_rows), "dbscan_noise_cap").round(4).to_string())


def stage_dbscan_minpts2d() -> None:
    """minPts = 2d rule of thumb (Sander et al., 1998), Euclidean."""
    rows = []
    for ds in DATASETS:
        D = data(ds)
        ms = 2 * D.X.shape[1]
        for eps in eps_candidates(D.X, ms, "euclidean"):
            res = DBSCANClusterer(eps=eps, min_samples=ms).fit(D.X).get_result()
            ev = EVAL.evaluate(D.X, res.labels, D.y).metrics
            rows.append({"dataset": ds, "min_samples": ms, "eps": eps, "k": res.n_clusters,
                         "noise": res.n_noise / len(D.y), "silhouette": ev["silhouette"],
                         "ari": ev["ari"]})
    print(save(pd.DataFrame(rows), "dbscan_minpts_2d").round(4).to_string())


def stage_dbscan_timing(repeats: int = 7) -> None:
    """Search-structure runtime with repeated timings (median per config)."""
    rows = []
    for ds in DATASETS:
        X = data(ds).X
        for metric in ("euclidean", "manhattan", "cosine"):
            algs = compatible_algorithms(metric)
            for ms in (3, 5, 10, 20):
                for eps in eps_candidates(X, ms, metric):
                    labels = {}
                    for alg in algs:
                        times = []
                        for _ in range(repeats):
                            res = DBSCANClusterer(eps=eps, min_samples=ms, metric=metric,
                                                  algorithm=alg).fit(X).get_result()
                            times.append(res.execution_time)
                        labels[alg] = res.labels
                        mean_t = float(np.mean(times))
                        rows.append({"dataset": ds, "metric": metric, "algorithm": alg,
                                     "min_samples": ms, "eps": eps,
                                     "time_median_ms": 1e3 * float(np.median(times)),
                                     "time_cv": float(np.std(times) / mean_t) if mean_t > 0 else 0.0})
                    ref = labels[algs[0]]
                    for alg in algs:
                        rows[-len(algs) + algs.index(alg)]["identical"] = bool(
                            np.array_equal(labels[alg], ref))
    df = save(pd.DataFrame(rows), "dbscan_timing_raw")
    summ = (df.groupby(["dataset", "metric", "algorithm"])
              .agg(median_ms=("time_median_ms", "median"),
                   q25=("time_median_ms", lambda s: s.quantile(0.25)),
                   q75=("time_median_ms", lambda s: s.quantile(0.75)),
                   mean_cv=("time_cv", "mean"), identical=("identical", "mean"),
                   n=("eps", "size")).reset_index())
    print(save(summ, "dbscan_timing").round(3).to_string())


def stage_dbscan_structure() -> None:
    """Cluster sizes of selected DBSCAN partitions; angular layout of TAO-Grid cosine clusters."""
    rows = []
    tab20 = matplotlib.colormaps["tab20"]
    for ds in DATASETS:
        cfg = _load_best_config(ds, "dbscan") or _DEFAULT_DBSCAN_PICKS.get(ds)
        if cfg is None:
            continue
        D = data(ds)
        lab = DBSCANClusterer(**cfg).fit(D.X).get_result().labels
        ids, counts = np.unique(lab, return_counts=True)
        rows.append({"dataset": ds, "sizes": dict(zip(ids.tolist(), counts.tolist()))})
        if ds == "grid":
            ang = np.degrees(np.arctan2(D.X[:, 1], D.X[:, 0]))
            spans = sorted((float(ang[lab == c].min()), float(ang[lab == c].max()), int(c))
                           for c in ids if c != -1)
            overlaps = sum(1 for (a0, a1, _), (b0, b1, _) in itertools.pairwise(spans) if b0 < a1)
            rows.append({"dataset": "grid_angles", "sizes": spans, "overlaps": overlaps})
            fig = _new_figure((3.4, 3.2))
            ax = fig.subplots()
            for i, c in enumerate([c for c in ids if c != -1]):
                ax.scatter(*D.X[lab == c].T, s=4, color=tab20(i % 20))
            ax.scatter(*D.X[lab == -1].T, s=4, color="black", label="noise")
            ax.set_xlabel("x (min-max scaled)")
            ax.set_ylabel("y (min-max scaled)")
            ax.set_aspect("equal")
            ax.legend(loc="upper left", markerscale=2)
            savefig(fig, "dbscan_grid_cosine")
    for r in rows:
        print(r)


def stage_distance_contrast() -> None:
    """Relative contrast of pairwise Euclidean distances per data set."""
    rows = []
    for ds in DATASETS:
        X = data(ds).X
        P = squareform(pdist(X))
        np.fill_diagonal(P, np.nan)
        dmin, dmax = np.nanmin(P, axis=1), np.nanmax(P, axis=1)
        pos = dmin > 0
        flat = P[np.isfinite(P)]
        rows.append({"dataset": ds, "d": X.shape[1], "n": X.shape[0],
                     "relative_contrast_median": float(np.median((dmax[pos] - dmin[pos]) / dmin[pos])),
                     "cv_pairwise": float(flat.std() / flat.mean()),
                     "duplicate_rows_frac": float((~pos).mean())})
    print(save(pd.DataFrame(rows), "distance_contrast").round(4).to_string())


# ---------------------------------------------------------------- BIRCH


def stage_birch_params() -> None:
    fig = _new_figure((12.5, 2.9))
    axes = fig.subplots(1, 4, gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
    bf_rows = []
    for i, ds in enumerate(DATASETS):
        b = sweep(ds)
        b = b[b.algorithm == "birch"].copy()
        b["K"] = b.param_n_clusters.fillna(0).astype(int)
        sil = b[b.K > 0].pivot_table(index="param_threshold", columns="K", values="silhouette_mean",
                                     dropna=False)
        kk = b[b.K > 0].pivot_table(index="param_threshold", columns="K", values="n_clusters_mean")
        sil = sil.reindex(kk.index)
        ax = axes[i]
        cmap = matplotlib.colormaps["viridis"].copy()
        cmap.set_bad("#dddddd")
        im = ax.imshow(np.ma.masked_invalid(sil.values), cmap=cmap, aspect="auto", vmin=np.nanmin(sil.values),
                       vmax=np.nanmax(sil.values))
        for (r, c), v in np.ndenumerate(sil.values):
            got, want = kk.values[r, c], sil.columns[c]
            txt = "1 cl." if np.isnan(v) else f"{v:.2f}"
            if got < want:
                txt += f"\n(K={got:.0f})"
            ax.text(c, r, txt, ha="center", va="center", fontsize=7.2,
                    color="black" if np.isnan(v) or v >= np.nanmean(sil.values) else "white")
        ax.set_xticks(range(sil.shape[1]), sil.columns)
        ax.set_yticks(range(sil.shape[0]), sil.index)
        ax.set_xlabel("requested n_clusters")
        ax.set_ylabel("threshold" if i == 0 else "")
        ax.set_title(LABEL[ds])
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        none = b[b.K == 0].groupby("param_threshold").n_subclusters_mean.mean()
        axes[3].plot(none.index, none.values, "o-", color=COLORS[i], label=LABEL[ds])
        for bf, g in b.groupby("param_branching_factor"):
            bf_rows.append({"dataset": ds, "branching_factor": int(bf),
                            "silhouette_mean_K_set": g[g.K > 0].silhouette_mean.mean(),
                            "leaves_mean_K_None": g[g.K == 0].n_subclusters_mean.mean()})
    axes[3].set_yscale("log")
    axes[3].set_xlabel("threshold")
    axes[3].set_ylabel("CF leaves (n_clusters=None)")
    axes[3].legend()
    fig.tight_layout()
    savefig(fig, "birch_params")
    print(save(pd.DataFrame(bf_rows), "birch_branching_factor").round(4).to_string())


def stage_birch_rerun() -> None:
    """Rerun BIRCH at threshold 0.05, K=2 on TAO-Grid and compare with the main sweep."""
    D = data("grid")
    main = sweep("grid")
    main = main[(main.algorithm == "birch") & (main.param_threshold == 0.05) & (main.param_n_clusters == 2)]
    rows = []
    for bf in (10, 25, 50):
        lab = BIRCHClusterer(threshold=0.05, branching_factor=bf, n_clusters=2).fit(D.X).get_result().labels
        ev = EVAL.evaluate(D.X, lab, D.y).metrics
        subset = main[main.param_branching_factor == bf]
        old = subset.iloc[0] if not subset.empty else None
        rows.append({
            "dataset": "grid", "threshold": 0.05, "K": 2, "branching_factor": bf,
            "ari_rerun": ev["ari"], "purity_rerun": ev["purity"], "silhouette_rerun": ev["silhouette"],
            "ari_main_sweep": float(old.ari_mean) if old is not None else np.nan,
            "purity_main_sweep": float(old.purity_mean) if old is not None else np.nan,
            "silhouette_main_sweep": float(old.silhouette_mean) if old is not None else np.nan,
        })
    print(save(pd.DataFrame(rows), "birch_threshold005_rerun").round(4).to_string())


def stage_birch_order(n_perm: int = 10) -> None:
    """Sensitivity of BIRCH to the presentation order of the rows."""
    rows = []
    for ds in DATASETS:
        cfg = _load_best_config(ds, "birch") or _DEFAULT_BIRCH_PICKS.get(ds)
        if cfg is None:
            continue
        th, bf, k = cfg["threshold"], cfg["branching_factor"], cfg["n_clusters"]
        D = data(ds)
        rng = np.random.default_rng(0)
        labs, sils, aris = [], [], []
        for _ in range(n_perm):
            perm = rng.permutation(len(D.y))
            lab = np.empty(len(D.y), dtype=int)
            lab[perm] = BIRCHClusterer(threshold=th, branching_factor=bf, n_clusters=k).fit(
                D.X[perm]).get_result().labels
            ev = EVAL.evaluate(D.X, lab, D.y).metrics
            labs.append(lab)
            sils.append(ev["silhouette"])
            aris.append(ev["ari"])
        pair = [adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)]
        rows.append({"dataset": ds, "threshold": th, "K": k,
                     "sil_mean": np.mean(sils), "sil_std": np.std(sils),
                     "ari_mean": np.mean(aris), "ari_std": np.std(aris),
                     "pairwise_ari_mean": np.mean(pair), "pairwise_ari_min": np.min(pair)})
    print(save(pd.DataFrame(rows), "birch_order").round(4).to_string())


# ---------------------------------------------------------------- K-Means


def stage_kmeans_k() -> None:
    fig = _new_figure((10.5, 4.7))
    axes = fig.subplots(2, 3, sharex=True)
    for i, ds in enumerate(DATASETS):
        k = sweep(ds)
        k = k[(k.algorithm == "kmeans") & (k.param_metric == "sqeuclidean")].sort_values(
            "param_n_clusters")
        x = k.param_n_clusters
        ax = axes[0, i]
        ax.plot(x, k.silhouette_mean, "o-", color=COLORS[0])
        ax.fill_between(x, k.silhouette_mean - k.silhouette_std, k.silhouette_mean + k.silhouette_std,
                        color=COLORS[0], alpha=0.2)
        ax.set_title(LABEL[ds])
        ax.set_ylabel("Silhouette (mean ± std)" if i == 0 else "")
        ax2 = axes[1, i]
        ax2.plot(x, k.inertia_mean, "s-", color=COLORS[1])
        ax2.set_xlabel("K")
        ax2.set_ylabel("SSE (mean over seeds)" if i == 0 else "")
    fig.tight_layout()
    savefig(fig, "kmeans_k_selection")


def stage_kmeans_metric() -> None:
    """Own K-Means with sq. Euclidean (mean) vs Manhattan (median): Silhouette in the matching metric."""
    rows = []
    for ds in DATASETS:
        D = data(ds)
        binary_cols = np.array([set(np.unique(D.X[:, j])) <= {0.0, 1.0} for j in range(D.X.shape[1])])
        for metric in ("sqeuclidean", "manhattan"):
            for K in range(2, 11):
                for s in SEEDS:
                    res = KMeansClusterer(n_clusters=K, metric=metric, random_state=s).fit(D.X).get_result()
                    C = np.asarray(res.metadata["cluster_centers"])
                    lab = res.labels
                    rows.append({
                        "dataset": ds, "metric": metric, "K": K, "seed": s,
                        "sil_euclidean": silhouette_score(D.X, lab, metric="euclidean"),
                        "sil_manhattan": silhouette_score(D.X, lab, metric="manhattan"),
                        "ari": adjusted_rand_score(D.y, lab), "n_iter": res.metadata["n_iter"],
                        "frac_binary_coords_01": float(np.isin(C[:, binary_cols], [0.0, 1.0]).mean())
                        if binary_cols.any() else np.nan,
                        "time_ms": 1e3 * res.execution_time,
                    })
    df = save(pd.DataFrame(rows), "kmeans_metric_raw")
    summ = df.groupby(["dataset", "metric"]).mean(numeric_only=True).drop(columns=["K", "seed"])
    print(save(summ.reset_index(), "kmeans_metric").round(4).to_string())


# ---------------------------------------------------------------- FCM


def fcm_row(ds, D, params, seed):
    params = dict(params)
    max_iter = params.pop("max_iter", MAX_ITER)
    res = FuzzyCMeansClusterer(random_state=seed, max_iter=max_iter, **params).fit(D.X).get_result()
    U = res.memberships
    C = U.shape[1]
    ev = EVAL.evaluate(D.X, res.labels, D.y).metrics
    pc = res.metadata["partition_coefficient"]
    return res, {
        "dataset": ds, "seed": seed, "n_effective": res.n_clusters,
        "silhouette": ev["silhouette"], "ari": ev["ari"], "pc": pc,
        "pc_norm": (pc - 1 / C) / (1 - 1 / C), "xb": res.metadata["xie_beni"],
        "mean_max_u": float(U.max(axis=1).mean()), "frac_max_u_below_0_9": float((U.max(axis=1) < 0.9).mean()),
        "objective": res.metadata["objective"], "n_iter": res.metadata["n_iter"],
        "converged": float(res.metadata["converged"]), "time_ms": 1e3 * res.execution_time,
    }


def stage_fcm_m() -> None:
    rows = []
    for ds in DATASETS:
        D = data(ds)
        for init in ("random_centers", "random_memberships"):
            for m in (1.1, 1.25, 1.5, 2.0, 2.5, 3.0):
                for C in range(2, 11):
                    for s in SEEDS:
                        _, r = fcm_row(ds, D, {"n_clusters": C, "m": m, "init": init,
                                               "stop_criterion": "centers", "tol": 1e-5}, s)
                        rows.append({**r, "init": init, "m": m, "C": C})
    df = save(pd.DataFrame(rows), "fcm_m_raw")
    agg = (df.groupby(["dataset", "init", "m", "C"])
             .agg(**{c: (c, "mean") for c in ["silhouette", "ari", "pc", "pc_norm", "xb", "n_effective",
                                               "mean_max_u", "frac_max_u_below_0_9", "n_iter",
                                               "converged", "time_ms"]},
                  silhouette_std=("silhouette", _pop_std), ari_std=("ari", _pop_std))
             .reset_index())
    save(agg, "fcm_m")
    rc = agg[agg.init == "random_centers"]
    print(rc.groupby(["dataset", "m"])[["silhouette", "pc_norm", "frac_max_u_below_0_9", "n_effective",
                                         "converged", "n_iter"]].mean().round(3).to_string())
    print(agg.groupby(["dataset", "init"])[["silhouette", "n_iter", "converged"]].mean().round(3).to_string())

    fig = _new_figure((10.5, 7.0))
    axes = fig.subplots(3, 3, sharex=True)
    for i, ds in enumerate(DATASETS):
        g = rc[rc.dataset == ds]
        for j, m in enumerate(sorted(g.m.unique())):
            h = g[g.m == m].sort_values("C")
            kw = {"color": COLORS[j], "marker": "o", "ms": 3.5, "lw": 1.3, "label": f"m={m:g}"}
            axes[0, i].plot(h.C, h.silhouette, **kw)
            axes[1, i].plot(h.C, h.n_effective, **kw)
            axes[2, i].plot(h.C, h.frac_max_u_below_0_9 * 100, **kw)
        axes[1, i].plot([2, 10], [2, 10], ":", color="gray", lw=1)
        axes[0, i].set_title(LABEL[ds])
        axes[2, i].set_xlabel("requested C")
    axes[0, 0].set_ylabel("Silhouette (argmax labels)")
    axes[1, 0].set_ylabel("non-empty crisp clusters")
    axes[2, 0].set_ylabel(r"points with $\max_j u_{ij} < 0.9$ (%)")
    axes[0, 2].legend(ncol=2)
    fig.tight_layout()
    savefig(fig, "fcm_m_study")


def _fcm_labels(X: np.ndarray, n_clusters: int, m: float, seed: int) -> np.ndarray:
    return (
        FuzzyCMeansClusterer(
            n_clusters=n_clusters, m=m, init="random_centers", max_iter=MAX_ITER, random_state=seed
        )
        .fit(X)
        .get_result()
        .labels
    )


def stage_fcm_m_agreement() -> None:
    """Agreement (ARI) of the crisp FCM partition at each m with the m=1.5 partition, per seed."""
    rows = []
    for ds in DATASETS:
        cfg = _load_best_config(ds, "fcm")
        C = int(cfg["n_clusters"]) if cfg and "n_clusters" in cfg else _DEFAULT_K_PICKS[ds]
        D = data(ds)
        for s in SEEDS:
            ref = _fcm_labels(D.X, C, 1.5, s)
            for m in (1.1, 1.25, 1.5, 2.0, 2.5, 3.0):
                rows.append({"dataset": ds, "C": C, "seed": s, "m": m,
                             "ari_vs_m1_5": adjusted_rand_score(ref, _fcm_labels(D.X, C, m, s))})
    df = save(pd.DataFrame(rows), "fcm_m_agreement_raw")
    summ = df.groupby(["dataset", "C", "m"]).ari_vs_m1_5.agg(["mean", "min"]).reset_index()
    print(save(summ, "fcm_m_agreement").round(4).to_string())


def stage_fcm_stop() -> None:
    """Stopping rules at the final configuration (m=1.5, random_centers), against a tight reference."""
    rows = []
    for ds in DATASETS:
        D = data(ds)
        for C in range(2, 11):
            for s in SEEDS:
                ref, rr = fcm_row(ds, D, {"n_clusters": C, "m": 1.5, "init": "random_centers",
                                          "stop_criterion": "centers", "tol": 1e-10, "max_iter": 5000}, s)
                for stop in ("centers", "memberships", "objective"):
                    for tol in (1e-3, 1e-5, 1e-7):
                        res, r = fcm_row(ds, D, {"n_clusters": C, "m": 1.5, "init": "random_centers",
                                                 "stop_criterion": stop, "tol": tol}, s)
                        rel_gap = (
                            (r["objective"] - rr["objective"]) / rr["objective"]
                            if rr["objective"] > 0
                            else 0.0
                        )
                        rows.append({**r, "C": C, "stop": stop, "tol": tol,
                                     "rel_obj_gap": rel_gap,
                                     "ari_vs_ref": adjusted_rand_score(ref.labels, res.labels),
                                     "ref_converged": rr["converged"]})
    df = save(pd.DataFrame(rows), "fcm_stop_raw")
    summ = (df.groupby(["dataset", "stop", "tol"])
              .agg(n_iter=("n_iter", "mean"), converged=("converged", "mean"),
                   silhouette=("silhouette", "mean"), rel_obj_gap=("rel_obj_gap", "mean"),
                   ari_vs_ref=("ari_vs_ref", "mean"), ref_converged=("ref_converged", "mean"))
              .reset_index())
    print(save(summ, "fcm_stop").to_string())


def stage_fcm_final() -> None:
    """Selected FCM configurations rerun with max_iter=1000."""
    rows = []
    for ds in DATASETS:
        cfg = _load_best_config(ds, "fcm") or {}
        C = int(cfg.get("n_clusters", _DEFAULT_K_PICKS[ds]))
        fcm_params = {
            "n_clusters": C,
            "m": cfg.get("m", 1.5),
            "init": cfg.get("init", "random_centers"),
            "stop_criterion": cfg.get("stop_criterion", "centers"),
            "tol": cfg.get("tol", 1e-5),
        }
        D = data(ds)
        for s in SEEDS:
            res, r = fcm_row(ds, D, fcm_params, s)
            ev = EVAL.evaluate(D.X, res.labels, D.y).metrics
            rows.append({**r, "C": C, "dbi": ev["davies_bouldin"], "purity": ev["purity"]})
    df = save(pd.DataFrame(rows), "fcm_final_raw")
    print(df.groupby("dataset").agg(["mean", _pop_std])[
        ["silhouette", "dbi", "ari", "purity", "n_iter", "converged", "time_ms"]].round(4).T.to_string())


# ---------------------------------------------------------------- cost


def _time(fn, repeats=5):
    ts = []
    for _ in range(repeats):
        res = fn()
        ts.append(res.execution_time)
    return res, float(np.median(ts))


def _fit_dbscan(X: np.ndarray, dbscan_kw: dict[str, Any]):
    return DBSCANClusterer(**dbscan_kw).fit(X).get_result()


def _fit_birch(X: np.ndarray, birch_kw: dict[str, Any], n_clusters: int):
    return BIRCHClusterer(**birch_kw, n_clusters=n_clusters).fit(X).get_result()


def _fit_kmeans(X: np.ndarray, n_clusters: int, seed: int):
    return KMeansClusterer(n_clusters=n_clusters, random_state=seed).fit(X).get_result()


def _fit_fcm(X: np.ndarray, n_clusters: int, seed: int):
    return FuzzyCMeansClusterer(
        n_clusters=n_clusters, m=1.5, init="random_centers", max_iter=MAX_ITER, random_state=seed
    ).fit(X).get_result()


def stage_scaling() -> None:
    """Runtime vs n (log-log slope), vs d at fixed n, vs K at fixed n and d; per iteration where iterative."""
    best: dict[str, dict[str, Any]] = {}
    for ds in DATASETS:
        db_cfg = _load_best_config(ds, "dbscan") or _DEFAULT_DBSCAN_PICKS[ds]
        bi_cfg = _load_best_config(ds, "birch") or _DEFAULT_BIRCH_PICKS[ds]
        bi_kw = {k: v for k, v in bi_cfg.items() if k != "n_clusters"}
        km_cfg = _load_best_config(ds, "kmeans")
        k_val = int(km_cfg["n_clusters"]) if km_cfg and "n_clusters" in km_cfg else _DEFAULT_K_PICKS[ds]
        best[ds] = {"dbscan": db_cfg, "birch": bi_kw, "K": k_val}
    rows = []

    def run_all(ds, X, K, tag, value, dbscan_kw):
        out = []
        r, t = _time(partial(_fit_dbscan, X, dbscan_kw))
        out.append(("DBSCAN", t, np.nan))
        # BIRCH runs at the same K as K-Means and FCM; its time is nearly flat in K.
        r, t = _time(partial(_fit_birch, X, best[ds]["birch"], K))
        out.append(("BIRCH", t, np.nan))
        for s in range(3):
            r, t = _time(partial(_fit_kmeans, X, K, s), 3)
            out.append(("K-Means", t, r.metadata["n_iter"]))
            r, t = _time(partial(_fit_fcm, X, K, s), 3)
            out.append(("FCM", t, r.metadata["n_iter"]))
        for alg, t, it in out:
            rows.append({"dataset": ds, "vary": tag, "value": value, "algorithm": alg,
                         "time_ms": 1e3 * t, "n_iter": it,
                         "time_per_iter_ms": 1e3 * t / it if pd.notna(it) and it > 0 else np.nan})

    rng = np.random.default_rng(0)
    for ds in DATASETS:
        X = data(ds).X
        K = best[ds]["K"]
        for frac in (0.25, 0.5, 0.75, 1.0):
            idx = rng.choice(len(X), round(frac * len(X)), replace=False)
            run_all(ds, X[idx], K, "n", len(idx), best[ds]["dbscan"])
    X = data("cmc").X
    for d in (2, 4, 6, 8, 10, 12):
        cols = np.sort(rng.choice(X.shape[1], d, replace=False))
        Xd = X[:, cols]
        kd = k_distance_curve(Xd, 20)
        eps = float(np.quantile(kd[kd > 0], 0.5))
        run_all("cmc", Xd, 3, "d", d, {"eps": eps, "min_samples": 20})
    for K in (2, 4, 6, 8, 10):
        run_all("cmc", X, K, "K", K, best["cmc"]["dbscan"])
    df = save(pd.DataFrame(rows), "scaling_raw")
    agg = df.groupby(["dataset", "vary", "value", "algorithm"]).median(numeric_only=True).reset_index()
    save(agg, "scaling")
    slopes = []
    for (ds, alg), g in agg[agg.vary == "n"].groupby(["dataset", "algorithm"]):
        slopes.append({"dataset": ds, "algorithm": alg,
                       "slope_total": np.polyfit(np.log(g.value), np.log(g.time_ms), 1)[0],
                       "slope_per_iter": np.polyfit(np.log(g.value), np.log(g.time_per_iter_ms), 1)[0]
                       if g.time_per_iter_ms.notna().all() else np.nan})
    print(save(pd.DataFrame(slopes), "scaling_slopes").round(2).to_string())
    print(agg[agg.vary != "n"].round(3).to_string())
    _plot_scaling(agg)


def stage_scaling_plot() -> None:
    """Redraw the scaling figure from scaling.csv without re-timing."""
    _plot_scaling(pd.read_csv(OUT / "scaling.csv"))


def _plot_scaling(agg: pd.DataFrame) -> None:
    fig = _new_figure((10.5, 2.8))
    axes = fig.subplots(1, 3)
    g = agg[(agg.vary == "n") & (agg.dataset == "cmc")]
    for i, alg in enumerate(["DBSCAN", "BIRCH", "K-Means", "FCM"]):
        h = g[g.algorithm == alg]
        axes[0].plot(h.value, h.time_ms, "o-", color=COLORS[i], label=alg)
        for j, (tag, ax) in enumerate([("d", axes[1]), ("K", axes[2])]):
            if tag == "K" and alg == "DBSCAN":
                continue
            h2 = agg[(agg.vary == tag) & (agg.algorithm == alg)]
            y = h2.time_per_iter_ms if alg in ("K-Means", "FCM") else h2.time_ms
            ax.plot(h2.value, y, "o-", color=COLORS[i], label=alg)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("n (cmc subsamples)")
    axes[0].set_ylabel("total time (ms)")
    axes[1].set_xlabel("d (random cmc columns, n=1473)")
    axes[2].set_xlabel("K (cmc, n=1473, d=12)")
    for ax in axes[1:]:
        ax.set_yscale("log")
        ax.set_ylabel("time (ms)\nK-Means/FCM: per iteration")
    axes[0].legend()
    fig.tight_layout()
    savefig(fig, "scaling")


STAGES = {
    "dbscan_params": stage_dbscan_params, "dbscan_minpts2d": stage_dbscan_minpts2d,
    "dbscan_timing": stage_dbscan_timing, "dbscan_structure": stage_dbscan_structure,
    "distance_contrast": stage_distance_contrast, "birch_params": stage_birch_params,
    "birch_rerun": stage_birch_rerun, "birch_order": stage_birch_order, "kmeans_k": stage_kmeans_k, "kmeans_metric": stage_kmeans_metric,
    "fcm_m": stage_fcm_m, "fcm_m_agreement": stage_fcm_m_agreement, "fcm_stop": stage_fcm_stop, "fcm_final": stage_fcm_final,
    "scaling": stage_scaling, "scaling_plot": stage_scaling_plot,
}



def run_diagnostics(
    sweep_dir: str | Path, data_root: str = "data", stages: Sequence[str] | None = None
) -> Path:
    """Run the diagnostics ``stages`` (all by default) on the sweep in ``sweep_dir``."""
    global SWEEP, OUT, FIG, DATA_ROOT
    SWEEP = Path(sweep_dir)
    missing = [ds for ds in DATASETS if not (SWEEP / ds / "clustering" / "aggregated_results.csv").exists()]
    if missing:
        raise SystemExit(f"{SWEEP} does not contain a finished 'cluster' run for {missing}.")
    OUT, FIG, DATA_ROOT = SWEEP / "diagnostics", SWEEP / "diagnostics" / "plots", data_root
    unknown = set(stages or ()) - set(STAGES)
    stages = stages or [name for name in STAGES if name != "scaling_plot"]
    if unknown:
        raise SystemExit(f"Unknown stages {sorted(unknown)}; choose from {list(STAGES)}.")
    with matplotlib.rc_context(RC_PARAMS):
        for name in stages:
            t0 = time.perf_counter()
            print(f"== {name}")
            STAGES[name]()
            print(f"   ({time.perf_counter() - t0:.1f} s)")
    return OUT
