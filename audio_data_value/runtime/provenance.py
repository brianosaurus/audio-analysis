"""Provenance capture (R-010, B-014).

Every marker and every result row carries the same provenance payload, so a
published number can be traced to a commit, a manifest, a package set, and a
device.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

TRACKED_PACKAGES = (
    "torch",
    "torchaudio",
    "transformers",
    "datasets",
    "jiwer",
    "soundfile",
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "matplotlib",
    "pydantic",
)


@lru_cache(maxsize=4)
def git_sha(repo: Path | None = None) -> str:
    """`<sha>` or `<sha>-dirty`, or `unknown` outside a git checkout."""
    cwd = str(repo) if repo else None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=cwd,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    try:
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=cwd,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):  # pragma: no cover
        dirty = ""
    return f"{sha}-dirty" if dirty else sha


@lru_cache(maxsize=1)
def package_versions() -> dict[str, str]:
    import importlib.metadata as md

    out: dict[str, str] = {"python": platform.python_version()}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = "absent"
    return out


@lru_cache(maxsize=1)
def platform_info() -> dict[str, str]:
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": ".".join(platform.python_version_tuple()[:2]),
        "implementation": sys.implementation.name,
    }


@lru_cache(maxsize=1)
def encoder_versions() -> dict[str, str]:
    """Versions of the codecs whose bytes participate in I-003 (RSK-07)."""
    out: dict[str, str] = {}
    try:
        import soundfile as sf

        out["libsndfile"] = sf.__libsndfile_version__
        out["soundfile"] = sf.__version__
    except Exception:  # pragma: no cover - soundfile always present in practice
        out["libsndfile"] = "absent"
    out["ffmpeg"] = _tool_version(["ffmpeg", "-version"])
    out["lame"] = _tool_version(["lame", "--version"])
    return out


def _tool_version(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return "absent"
    line = (proc.stdout or proc.stderr).splitlines()
    return line[0].strip() if line else "unknown"


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Provenance:
    git_sha: str
    package_versions: dict[str, str]
    platform: dict[str, str]
    encoder_versions: dict[str, str]

    @classmethod
    def capture(cls, repo: Path | None = None) -> Provenance:
        return cls(
            git_sha=git_sha(repo),
            package_versions=dict(package_versions()),
            platform=dict(platform_info()),
            encoder_versions=dict(encoder_versions()),
        )
