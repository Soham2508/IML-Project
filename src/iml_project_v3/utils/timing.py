"""Timing a block of code while recording the warnings it raises."""

from __future__ import annotations

import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

__all__ = ["TimedBlock", "timed_with_warnings"]


@dataclass
class TimedBlock:
    """Filled when the ``timed_with_warnings`` block exits."""

    elapsed: float = 0.0
    warnings: list[str] = field(default_factory=list)


@contextmanager
def timed_with_warnings() -> Iterator[TimedBlock]:
    """Time the block with ``time.perf_counter`` and record every warning message raised in it."""
    block = TimedBlock()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.perf_counter()
        try:
            yield block
        finally:
            block.elapsed = time.perf_counter() - start
            block.warnings = [str(w.message) for w in caught]
