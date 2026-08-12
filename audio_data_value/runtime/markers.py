"""The `_COMPLETE` marker protocol (I-008, I-009, B-008).

A marker is a JSON file written last, atomically, after the unit's outputs are
durable. Its absence means "interrupted, rebuild". Its presence with hashes that
disagree with the current manifest means *drift*: a refusal, never a silent
rebuild — retraining 34 runs because a YAML comment changed is worse than an
error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import DriftError
from .atomic import fsync_dir, write_json_atomic
from .paths import marker_path

MARKER_SCHEMA_VERSION = 1

#: Fields compared when deciding whether a completed unit drifted.
DRIFT_FIELDS = ("experiment_hash", "unit_params_hash")


@dataclass
class Marker:
    experiment_hash: str
    unit_params_hash: str
    unit_kind: str
    unit_id: str
    replicate: int | None = None
    perturb_seed: int | None = None
    train_seed: int | None = None
    recipe_hash: str | None = None
    eval_protocol_hash: str | None = None
    hypotheses_hash: str | None = None
    git_sha: str | None = None
    package_versions: dict[str, str] = field(default_factory=dict)
    platform: dict[str, str] = field(default_factory=dict)
    encoder_versions: dict[str, str] = field(default_factory=dict)
    output_count: int = 0
    output_digest: str = ""
    finished_at: str = ""
    schema_version: int = MARKER_SCHEMA_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "experiment_hash": self.experiment_hash,
            "unit_params_hash": self.unit_params_hash,
            "unit_kind": self.unit_kind,
            "unit_id": self.unit_id,
            "replicate": self.replicate,
            "perturb_seed": self.perturb_seed,
            "train_seed": self.train_seed,
            "recipe_hash": self.recipe_hash,
            "eval_protocol_hash": self.eval_protocol_hash,
            "hypotheses_hash": self.hypotheses_hash,
            "git_sha": self.git_sha,
            "package_versions": self.package_versions,
            "platform": self.platform,
            "encoder_versions": self.encoder_versions,
            "output_count": self.output_count,
            "output_digest": self.output_digest,
            "finished_at": self.finished_at,
        }
        payload.update(self.extra)
        return payload


def read_marker(unit_dir: Path) -> dict[str, Any] | None:
    path = marker_path(unit_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        # An unreadable marker is indistinguishable from an interrupted unit.
        return None
    return data if isinstance(data, dict) else None


def finalize(unit_dir: Path, marker: Marker) -> Path:
    """Write ``marker`` last, after fsyncing the unit's directory (I-008)."""
    unit_dir.mkdir(parents=True, exist_ok=True)
    fsync_dir(unit_dir)
    path = marker_path(unit_dir)
    write_json_atomic(path, marker.to_json())
    return path


def is_complete(unit_dir: Path) -> bool:
    return read_marker(unit_dir) is not None


def check_drift(unit_dir: Path, expected: Marker, force: bool = False) -> bool:
    """Return True when the unit is complete and current; raise on drift.

    Returns False when the unit has no marker (so it must be built). When
    ``force`` is set, a drifted or complete unit is reported as incomplete so it
    is rebuilt, which is the only override (§6).
    """
    existing = read_marker(unit_dir)
    if existing is None:
        return False
    if force:
        return False
    changed = [f for f in DRIFT_FIELDS if existing.get(f) != getattr(expected, f)]
    if changed:
        detail = "; ".join(
            f"{f}: marker={existing.get(f)!r} manifest={getattr(expected, f)!r}" for f in changed
        )
        raise DriftError(
            f"{expected.unit_kind} {expected.unit_id!r} at {unit_dir} was completed under a "
            f"different configuration ({detail}). Re-run with --force to destroy and rebuild "
            f"{unit_dir} and everything derived from it (B-008)."
        )
    return True
