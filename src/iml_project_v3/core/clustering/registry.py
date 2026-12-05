"""Catalogue of the clustering algorithms: one place for names, classes and properties."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from iml_project_v3.core.clustering.base import BaseClusterer
from iml_project_v3.core.clustering.birch import BIRCHClusterer
from iml_project_v3.core.clustering.dbscan import DBSCANClusterer
from iml_project_v3.core.clustering.fuzzy_cmeans import FuzzyCMeansClusterer
from iml_project_v3.core.clustering.kmeans import KMeansClusterer
from iml_project_v3.core.clustering.kmeans_plus_plus import KMeansPlusPlusClusterer
from iml_project_v3.core.clustering.kprototypes import KPrototypesClusterer

__all__ = [
    "ALGORITHMS",
    "ALGORITHM_SPECS",
    "DISPLAY_NAMES",
    "SEEDED_ALGORITHMS",
    "AlgorithmSpec",
    "build_clusterer",
    "get_spec",
]


@dataclass(frozen=True)
class AlgorithmSpec:
    """How the experiments use one algorithm.

    * ``seeded``: random initialisation, so it is run once per seed.
    * ``uses_mixed_data``: clusters the mixed view (numeric + category codes)
      instead of the fully numeric encoding.
    * ``reported_metadata``: ``ClusterResult.metadata`` keys copied into result tables.
    """

    key: str
    display_name: str
    clusterer: type[BaseClusterer]
    seeded: bool
    uses_mixed_data: bool = False
    reported_metadata: tuple[str, ...] = ()

    @property
    def file_slug(self) -> str:
        """``key`` usable in file names (``kmeans++`` -> ``kmeanspp``)."""
        return self.key.replace("+", "p")


ALGORITHM_SPECS: dict[str, AlgorithmSpec] = {
    spec.key: spec
    for spec in (
        AlgorithmSpec("dbscan", "DBSCAN", DBSCANClusterer, seeded=False),
        AlgorithmSpec(
            "birch", "BIRCH", BIRCHClusterer, seeded=False, reported_metadata=("n_subclusters",)
        ),
        AlgorithmSpec(
            "kmeans", "K-Means", KMeansClusterer, seeded=True,
            reported_metadata=("inertia", "n_iter", "converged"),
        ),
        AlgorithmSpec(
            "kmeans++", "K-Means++", KMeansPlusPlusClusterer, seeded=True,
            reported_metadata=("inertia", "n_iter", "converged"),
        ),
        AlgorithmSpec(
            "kprototypes", "K-Prototypes", KPrototypesClusterer, seeded=True,
            uses_mixed_data=True, reported_metadata=("cost", "gamma_used", "n_iter", "converged"),
        ),
        AlgorithmSpec(
            "fcm", "Fuzzy C-Means", FuzzyCMeansClusterer, seeded=True,
            reported_metadata=(
                "objective", "partition_coefficient", "partition_entropy", "xie_beni",
                "n_iter", "converged",
            ),
        ),
    )
}

ALGORITHMS: tuple[str, ...] = tuple(ALGORITHM_SPECS)
SEEDED_ALGORITHMS: frozenset[str] = frozenset(k for k, s in ALGORITHM_SPECS.items() if s.seeded)
DISPLAY_NAMES: dict[str, str] = {k: s.display_name for k, s in ALGORITHM_SPECS.items()}


def get_spec(algorithm: str) -> AlgorithmSpec:
    """The ``AlgorithmSpec`` of ``algorithm``; ``ValueError`` for an unknown key."""
    if algorithm not in ALGORITHM_SPECS:
        raise ValueError(f"Unknown algorithm {algorithm!r}; choose from {ALGORITHMS}.")
    return ALGORITHM_SPECS[algorithm]


def build_clusterer(algorithm: str, params: dict[str, Any]) -> BaseClusterer:
    """Instantiate ``algorithm`` with constructor ``params``."""
    return get_spec(algorithm).clusterer(**params)
