"""Result types and label conventions shared by the algorithms, the evaluator and the runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

NOISE_LABEL: int = -1


def is_noise_label(label: Any) -> bool:
    """True iff ``label`` is the integer noise label ``-1`` (bools and floats are not noise)."""
    return (
        not isinstance(label, (bool, np.bool_))
        and isinstance(label, (int, np.integer))
        and int(label) == NOISE_LABEL
    )


@dataclass
class ClusterResult:
    """Output of one clustering run.

    ``labels`` are int64 cluster IDs (``NOISE_LABEL`` marks noise); ``memberships``
    is the ``(n_samples, n_clusters)`` fuzzy partition for FCM and ``None``
    otherwise. ``execution_time`` is in seconds and covers the algorithm only.
    """

    algorithm: str
    labels: npt.NDArray[np.int64]
    memberships: npt.NDArray[np.float64] | None
    n_clusters: int
    n_noise: int
    execution_time: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Metrics of one run (``ClusteringEvaluator.evaluate``) or of several (``aggregate_results``)."""

    metrics: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)
