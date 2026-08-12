"""Structured, single-line logging shared by every stage."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

_CONFIGURED = False


def configure(verbose: bool = False) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s %(message)s"))
    root = logging.getLogger("adv")
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get(name: str) -> logging.Logger:
    return logging.getLogger(f"adv.{name}")


@contextmanager
def timed(logger: logging.Logger, what: str) -> Iterator[dict[str, float]]:
    started = time.perf_counter()
    box = {"seconds": 0.0}
    logger.info("%s: start", what)
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - started
        logger.info("%s: done in %.2fs", what, box["seconds"])
