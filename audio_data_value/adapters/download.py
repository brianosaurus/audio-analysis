"""Split acquisition: resume-safe download, published-MD5 verification, extraction (D-09).

OpenSLR publishes MD5 (`https://www.openslr.org/resources/12/md5sum.txt`), so
MD5 is the authoritative check and the manifest records where the value came
from and when. An optional `local_sha256` is explicitly labelled as locally
computed after MD5 verification — calling a locally derived digest "published"
would be a false provenance claim.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

from ..errors import DownloadError
from ..runtime.atomic import fsync_dir
from ..runtime.log import get

log = get("download")

CHUNK = 1 << 20


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, target: Path) -> Path:
    """Download ``url`` to ``target`` via a `.part` file, resuming if one exists."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url)
    if existing:
        request.add_header("Range", f"bytes={existing}-")
    try:
        with urllib.request.urlopen(request) as response:
            mode = "ab" if existing and response.status == 206 else "wb"
            if mode == "wb":
                existing = 0
            with part.open(mode) as handle:
                shutil.copyfileobj(response, handle, CHUNK)
    except (urllib.error.URLError, OSError) as exc:
        raise DownloadError(f"failed to download {url} to {part}: {exc}") from exc
    part.replace(target)
    fsync_dir(target.parent)
    return target


def verify(archive: Path, md5: str, checksum_source_url: str, local_sha256: str | None) -> None:
    """Verify the published MD5, then the optional locally computed SHA-256 (D-09)."""
    actual = file_md5(archive)
    if actual != md5:
        raise DownloadError(
            f"checksum mismatch for {archive}: computed MD5 {actual}, manifest declares {md5} "
            f"(published at {checksum_source_url}). The archive was left in place for "
            "inspection; no pool was marked complete."
        )
    if local_sha256:
        actual_sha = file_sha256(archive)
        if actual_sha != local_sha256:
            raise DownloadError(
                f"local_sha256 mismatch for {archive}: computed {actual_sha}, manifest "
                f"declares {local_sha256} (locally computed, not published)"
            )


def extract(archive: Path, dest: Path, archive_subdir: str) -> Path:
    """Extract ``archive_subdir`` out of ``archive`` into ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.with_name(dest.name + ".extracting")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        with tarfile.open(archive, "r:*") as tar:
            members = [m for m in tar.getmembers() if m.name.startswith(archive_subdir)]
            if not members:
                raise DownloadError(
                    f"{archive}: no entries under {archive_subdir!r}; "
                    "check splits.<name>.source.archive_subdir"
                )
            tar.extractall(staging, members=members, filter="data")
        produced = staging / archive_subdir
        if not produced.exists():
            raise DownloadError(f"{archive}: {archive_subdir!r} missing after extraction")
        if dest.exists():
            shutil.rmtree(dest)
        produced.replace(dest)
        fsync_dir(dest.parent)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return dest
