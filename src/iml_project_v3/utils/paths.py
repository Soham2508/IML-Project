"""Output-folder conventions (same as Work 2)."""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["get_next_experiment_dir"]

_EXPERIMENT_DIR = re.compile(r"^experiment_results_(\d+)$")


def get_next_experiment_dir(base_results_dir: str | Path = "results") -> Path:
    """Create and return the next free ``{base}/experiment_results_{N}`` folder."""
    base = Path(base_results_dir)
    base.mkdir(parents=True, exist_ok=True)
    numbers = [
        int(match.group(1))
        for path in base.iterdir()
        if path.is_dir() and (match := _EXPERIMENT_DIR.match(path.name))
    ]
    path = base / f"experiment_results_{max(numbers, default=0) + 1}"
    path.mkdir(parents=True, exist_ok=True)
    return path
