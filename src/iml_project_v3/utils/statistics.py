"""Small statistics shared by the parameter curves, the evaluator and the analyses."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from iml_project_v3.utils.validation import check_int_sequence

__all__ = ["nan_mean_std", "run_k_seed_sweep", "summarize_per_seed"]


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


def run_k_seed_sweep(
    k_values: Sequence[int],
    seeds: Sequence[int],
    run: Callable[[int, int], Mapping[str, float]],
    metric_names: Sequence[str],
    *,
    k_name: str = "k_values",
) -> dict[str, Any]:
    """Call ``run(k, seed)`` for every K and seed and summarise each metric per K.

    Returns ``{k_name: [...], "seeds": [...]}`` plus, for every name in
    ``metric_names``, the ``_mean`` / ``_std`` / ``_per_seed`` lists of
    ``summarize_per_seed`` aligned with the K values.
    """
    k_list = check_int_sequence(k_name, k_values, min_value=1)
    seed_list = check_int_sequence("seeds", seeds, min_value=0)
    per_seed: dict[str, list[list[float]]] = {name: [] for name in metric_names}
    for k in k_list:
        rows: dict[str, list[float]] = {name: [] for name in metric_names}
        for seed in seed_list:
            values = run(k, seed)
            for name in metric_names:
                rows[name].append(float(values[name]))
        for name in metric_names:
            per_seed[name].append(rows[name])
    sweep: dict[str, Any] = {k_name: k_list, "seeds": seed_list}
    for name in metric_names:
        sweep.update(summarize_per_seed(name, per_seed[name]))
    return sweep
