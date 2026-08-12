"""Workspace layout (UPDATED_PROJECT_PLAN.md §6).

Every path in the project is produced here, so the replicate key `r<n>` cannot
be forgotten at a call site (I-023) and no stage can invent a location that the
completion protocol does not cover.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

COMPLETE = "_COMPLETE"
LOCK = ".lock"


@dataclass(frozen=True)
class Workspace:
    root: Path

    # -- top level ---------------------------------------------------------

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def pools(self) -> Path:
        return self.data / "pools"

    @property
    def stress(self) -> Path:
        return self.data / "stress"

    @property
    def noise_donor(self) -> Path:
        return self.data / "noise_donor"

    @property
    def cells(self) -> Path:
        return self.data / "cells"

    @property
    def quarantine(self) -> Path:
        return self.data / "quarantine"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def results(self) -> Path:
        return self.root / "results"

    # -- units -------------------------------------------------------------

    def raw_split(self, split: str) -> Path:
        return self.raw / split

    def pool(self, pool_id: str) -> Path:
        return self.pools / pool_id

    def stress_set(self, stress_id: str) -> Path:
        return self.stress / stress_id

    def instance(self, cell_id: str, replicate: int) -> Path:
        return self.cells / cell_id / f"r{replicate}"

    def run_dir(self, cell_id: str, replicate: int) -> Path:
        return self.runs / cell_id / f"r{replicate}"

    def checkpoint_last(self, cell_id: str, replicate: int) -> Path:
        return self.run_dir(cell_id, replicate) / "checkpoint-last"

    # -- results -----------------------------------------------------------

    @property
    def clips_dir(self) -> Path:
        return self.results / "clips"

    @property
    def rows_dir(self) -> Path:
        return self.results / "rows"

    @property
    def published(self) -> Path:
        return self.results / "published"

    @property
    def analysis(self) -> Path:
        return self.results / "analysis"

    @property
    def results_view(self) -> Path:
        return self.results / "results.parquet"

    @property
    def results_lock(self) -> Path:
        return self.results / ".lock"

    def result_key(self, cell_id: str, replicate: int, test_set: str) -> str:
        return f"{cell_id}__r{replicate}__{test_set}"

    def clip_file(self, cell_id: str, replicate: int, test_set: str) -> Path:
        return self.clips_dir / f"{self.result_key(cell_id, replicate, test_set)}.parquet"

    def row_file(self, cell_id: str, replicate: int, test_set: str) -> Path:
        return self.rows_dir / f"{self.result_key(cell_id, replicate, test_set)}.parquet"


def marker_path(unit_dir: Path) -> Path:
    return unit_dir / COMPLETE


def lock_path(unit_dir: Path) -> Path:
    return unit_dir / LOCK
