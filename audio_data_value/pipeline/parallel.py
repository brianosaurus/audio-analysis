"""Deterministic parallel map over clips (§13, I-007).

Per-clip work derives its own seed, so the result of a parallel run is
byte-identical to a serial one; the only thing this helper has to guarantee is
that results come back in input order.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def pmap(fn: Callable[[T], R], items: Sequence[T], workers: int) -> list[R]:
    """Map ``fn`` over ``items``, preserving input order.

    ``workers <= 1`` runs in-process, which is what the test suite and the smoke
    chain use; a process pool is only worth its startup cost on real pools.
    """
    if workers <= 1 or len(items) < 2:
        return [fn(item) for item in items]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items, chunksize=max(1, len(items) // (workers * 4) or 1)))


def as_payloads(items: Sequence[Any]) -> list[Any]:
    return list(items)
