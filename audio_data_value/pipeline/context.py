"""Shared stage context and small helpers every pipeline needs."""

from __future__ import annotations

import contextlib
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..domain.hashing import sha256_hex
from ..domain.qc import QC_COLUMNS, QCRecord
from ..errors import DataQualityError
from ..manifest import Manifest
from ..runtime.atomic import atomic_path
from ..runtime.markers import Marker
from ..runtime.paths import Workspace
from ..runtime.provenance import Provenance, utc_now


@dataclass
class Context:
    """Everything a stage needs that is not the manifest itself."""

    man: Manifest
    ws: Workspace
    prov: Provenance
    device: str = "cpu"
    force: bool = False
    workers: int = 1
    smoke: bool = False

    def marker(self, unit_kind: str, unit_id: str, unit_params: Any, **extra: Any) -> Marker:
        return Marker(
            experiment_hash=self.man.experiment_hash,
            unit_params_hash=sha256_hex(unit_params),
            unit_kind=unit_kind,
            unit_id=unit_id,
            recipe_hash=self.man.recipe_hash,
            eval_protocol_hash=self.man.eval_protocol_hash,
            hypotheses_hash=self.man.hypotheses_hash,
            git_sha=self.prov.git_sha,
            package_versions=self.prov.package_versions,
            platform=self.prov.platform,
            encoder_versions=self.prov.encoder_versions,
            finished_at=utc_now(),
            **extra,
        )


def write_qc(path: Path, records: Sequence[QCRecord]) -> Path:
    """Write a `qc.parquet` with a stable column set (R-008)."""
    frame = pd.DataFrame([r.to_dict() for r in records], columns=list(QC_COLUMNS))
    with atomic_path(path, suffix=".parquet.tmp") as tmp:
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), tmp, compression="zstd")
    return path


def read_qc(path: Path) -> pd.DataFrame:
    frame: pd.DataFrame = pq.read_table(path).to_pandas()
    return frame


def quarantine(ws: Workspace, scope: str, clip_id: str, source: Path, reason: str) -> Path:
    """Move a copy of an undecodable clip aside so it can be inspected (B-006)."""
    target = ws.quarantine / scope / f"{clip_id}{source.suffix or '.bin'}"
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(source, target)
    except OSError:
        target.write_bytes(b"")
    (target.with_suffix(target.suffix + ".reason.txt")).write_text(f"{reason}\n")
    return target


def enforce_quarantine_limit(man: Manifest, unit_id: str, n_quarantined: int, n_total: int) -> None:
    """Abort a unit rather than silently shrinking it (§12)."""
    if n_total == 0:
        return
    frac = n_quarantined / n_total
    limit = man.m.limits.max_quarantine_frac
    if frac > limit:
        raise DataQualityError(
            f"{unit_id}: quarantined {n_quarantined}/{n_total} clips ({frac:.1%}), above "
            f"limits.max_quarantine_frac ({limit:.1%}). Refusing to silently build a smaller "
            "unit; inspect data/quarantine/ and fix the source data."
        )


def make_read_only(root: Path) -> None:
    """Defence in depth for immutable trees; not the enforcement mechanism (D-21)."""
    for path in root.rglob("*"):
        if path.is_file():
            with contextlib.suppress(OSError):  # best effort (D-21)
                os.chmod(path, 0o444)


def make_writable(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_file():
            with contextlib.suppress(OSError):  # best effort (D-21)
                os.chmod(path, 0o644)


def remove_tree(path: Path) -> None:
    if path.exists():
        make_writable(path)
        shutil.rmtree(path, ignore_errors=True)


def default_workers() -> int:
    return min(8, os.cpu_count() or 1)
