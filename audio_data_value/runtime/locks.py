"""Advisory per-unit and global locks (B-010, I-027).

A second concurrent invocation on the same pool, instance, run, or on
`results/.lock` is refused immediately and names the holder, rather than being
allowed to interleave writes.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC
from pathlib import Path
from typing import IO

from ..errors import LockHeldError

try:  # pragma: no cover - platform branch
    import fcntl

    _HAVE_FLOCK = True
except ImportError:  # pragma: no cover - Windows
    _HAVE_FLOCK = False


def _describe(path: Path) -> str:
    try:
        info = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return "an unidentified process"
    return f"pid {info.get('pid')} on host {info.get('host')} (since {info.get('since')})"


@contextmanager
def unit_lock(path: Path, unit_id: str) -> Iterator[None]:
    """Hold an exclusive advisory lock on ``path`` for the duration of the block."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle: IO[str] = path.open("a+")
    try:
        if _HAVE_FLOCK:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise LockHeldError(
                    f"another invocation is already working on {unit_id!r}: "
                    f"{_describe(path)} holds {path}. Wait for it to finish, or run a "
                    "different cell/replicate (B-010)."
                ) from exc
        handle.seek(0)
        handle.truncate()
        handle.write(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "unit": unit_id,
                    "since": _now(),
                }
            )
        )
        handle.flush()
        yield
    finally:
        if _HAVE_FLOCK:
            with contextlib.suppress(OSError):
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _now() -> str:
    from datetime import datetime

    return datetime.now(UTC).isoformat(timespec="seconds")
