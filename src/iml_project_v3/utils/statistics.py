"""Small statistics shared by the parameter curves, the evaluator and the analyses."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def nan_mean_std(values: Iterable[float]) -> tuple[float, float, int]:
    """Mean, population std (ddof=0) and count of the non-NaN values; NaN, NaN, 0 if none."""
    finite = [float(v) for v in values if not math.isnan(v)]
    if not finite:
        return float("nan"), float("nan"), 0
    mean = math.fsum(finite) / len(finite)
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in finite) / len(finite))
    return mean, std, len(finite)


def summarize_per_seed(
    name: str, per_seed: Sequence[Sequence[float]]
) -> dict[str, list]:
    """``{name}_mean``, ``{name}_std`` and ``{name}_per_seed`` for a parameter sweep.

    ``per_seed[i]`` holds one value per seed for the i-th parameter value.
    """
    stats = [nan_mean_std(row) for row in per_seed]
    return {
        f"{name}_mean": [s[0] for s in stats],
        f"{name}_std": [s[1] for s in stats],
        f"{name}_per_seed": [list(row) for row in per_seed],
    }
